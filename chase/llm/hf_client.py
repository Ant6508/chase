"""Client LLM sur la pile transformers bf16 (jalon 3, A4) : même contrat que LMStudioClient.

Le prompt est rendu par le gabarit du GGUF qu'utilisait LM Studio (gemma_format), la
réponse est générée par le moteur partagé (hf_engine.HFEngine, ou tout objet qui a ses
méthodes `encode`, `decode` et `generate`), puis lue dans la syntaxe native de Gemma 4.
Validation, relances et repli sont ceux de LMStudioClient, avec les mêmes messages
d'erreur. Ce module n'importe pas torch : les tests le font tourner sur un faux moteur.
"""

from __future__ import annotations

import json
import time

from ..moves import Move
from .client import LLMCallResult, _clean, accept_message, move_tool
from .config import LLMConfig
from .gemma_format import encode_with_slot, parse_completion, render_prompt
from .message import A2_SPEC, MessageSpec
from .prompts import LATENT_SLOT


class TransformersClient:
    """Un appel = un tour isolé, comme LMStudioClient. `timeout_s` n'a pas d'objet ici :
    le moteur tourne dans le processus."""

    def __init__(self, cfg: LLMConfig, engine):
        self.cfg = cfg
        self.engine = engine

    def decide(self, system_prompt: str, user_prompt: str,
               message_spec: MessageSpec | None = None) -> LLMCallResult:
        prompt_ids = self.engine.encode(render_prompt(system_prompt, user_prompt,
                                                      [move_tool(message_spec)]))
        return self._decide(prompt_ids, None, lambda args: accept_message(args, message_spec))

    def decide_latent(self, system_prompt: str, user_prompt: str, latent=None) -> LLMCallResult:
        """Un tour d'A4 : le prompt et l'outil d'A2, et la validation d'A4 (spec A4, § La
        validation) : l'appel doit avoir un argument `message`, sans schéma à respecter.
        Avec `latent` (m vecteurs), le prompt utilisateur porte LATENT_SLOT, que les
        vecteurs remplacent ; sans, il porte un message texte ou son absence."""
        text = render_prompt(system_prompt, user_prompt, [move_tool(A2_SPEC)])
        if latent is None:
            if LATENT_SLOT in user_prompt:  # le texte du marqueur ne part jamais au modèle
                raise ValueError("le prompt porte le marqueur du message latent, sans latent à injecter")
            return self._decide(self.engine.encode(text), None, _has_message)
        self._check_latent(latent)
        prompt_ids, start = encode_with_slot(self.engine.encode, text, LATENT_SLOT, len(latent),
                                             self.engine.pad_id)
        return self._decide(prompt_ids, (start, latent), _has_message)

    def _check_latent(self, latent) -> None:
        """Le latent doit être (m, hidden_size), vérifié avant les tentatives : levée dans le
        moteur, une erreur de forme serait rangée en « génération en échec », et chaque
        décision finirait en repli au lieu de faire planter le programme. Sans torch, on lit
        `ndim` et `shape` comme ceux d'un tenseur ; la largeur n'est vérifiée qu'avec un vrai
        moteur (attribut `model`)."""
        if getattr(latent, "ndim", None) != 2:
            raise ValueError("le message latent doit être un tenseur 2-D (m, hidden_size)")
        model = getattr(self.engine, "model", None)
        if model is not None and latent.shape[1] != model.config.hidden_size:
            raise ValueError(f"message latent de largeur {latent.shape[1]}, "
                             f"{model.config.hidden_size} attendue")

    def _decide(self, prompt_ids: list[int], slot, accept) -> LLMCallResult:
        """Tentatives, relances et repli communs ; `accept(arguments)` rend (message
        validé, None) ou (None, motif du rejet)."""
        errors: list[str] = []
        last_thinking, last_raw, last_finish, last_ids = "", "", "", []
        for attempt in range(self.cfg.max_retries + 1):
            t0 = time.monotonic()
            try:
                gen = self.engine.generate(prompt_ids, self.cfg.max_tokens, slot=slot)
            except Exception as exc:
                errors.append(f"génération en échec : {exc!r}")
                continue
            latency_ms = (time.monotonic() - t0) * 1000
            # comme LMStudioClient : une réponse qu'on ne sait pas lire est une tentative
            # échouée, jamais une exception qui sortirait de decide
            try:
                turn = parse_completion(self.engine.decode(gen.ids))
                # mêmes valeurs que LM Studio : « length » si le plafond coupe la réponse
                finish = ("length" if gen.finish_reason == "length"
                          else "tool_calls" if turn.arguments is not None else "stop")
                last_finish, last_thinking, last_ids = finish, _clean(turn.thinking), list(gen.ids)
                direction = (turn.arguments or {}).get("direction")
                if turn.name != "move" or not isinstance(direction, str) \
                        or direction not in Move.__members__:
                    errors.append(f"réponse sans appel d'outil valide (finish_reason={finish})")
                    continue
                # JSON compact, comme la réécriture de LM Studio dans les traces
                last_raw = json.dumps(turn.arguments, ensure_ascii=False, separators=(",", ":"))
                message, problem = accept(turn.arguments)
                if problem is not None:
                    errors.append(f"message invalide : {problem}")
                    continue
                return LLMCallResult(
                    move=Move[direction],
                    reasoning=_clean(str(turn.arguments.get("reasoning", ""))),
                    prompt_tokens=len(prompt_ids),
                    # LM Studio compte le token d'arrêt ; completion_ids ne le garde pas
                    completion_tokens=len(gen.ids) + (gen.finish_reason == "stop"),
                    latency_ms=latency_ms,
                    retries=attempt,
                    fallback=False,
                    thinking=last_thinking,
                    message=message,
                    raw_arguments=last_raw,
                    finish_reason=finish,
                    attempt_errors=errors,
                    completion_ids=last_ids,
                )
            except Exception as exc:
                errors.append(f"réponse illisible : {exc!r}")
        return LLMCallResult(
            move=Move.STAY,
            reasoning=f"repli après échec : {errors[-1] if errors else ''}",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0.0,
            retries=self.cfg.max_retries,
            fallback=True,
            thinking=last_thinking,
            raw_arguments=last_raw,
            finish_reason=last_finish,
            attempt_errors=errors,
            completion_ids=last_ids,
        )


def _has_message(arguments: dict) -> tuple[None, str | None]:
    """Validation d'A4 : le déroulé latent part de la valeur de `message`, qui doit exister.
    Le message texte n'est jamais transmis : il n'est pas rendu."""
    return (None, None) if "message" in arguments else (None, "pas d'argument `message`")
