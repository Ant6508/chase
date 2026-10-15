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
from .gemma_format import parse_completion, render_prompt
from .message import MessageSpec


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
        errors: list[str] = []
        last_thinking, last_raw, last_finish, last_ids = "", "", "", []
        for attempt in range(self.cfg.max_retries + 1):
            t0 = time.monotonic()
            try:
                gen = self.engine.generate(prompt_ids, self.cfg.max_tokens)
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
                message, problem = accept_message(turn.arguments, message_spec)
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
