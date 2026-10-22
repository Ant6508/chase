"""Moteur transformers d'A4 : une copie de gemma-4-12B-it, des lots formés à la volée.

Les threads des parties (run_llm --concurrency) appellent `generate` en même temps ;
un fil de travail réunit les requêtes arrivées dans une courte fenêtre et les passe
ensemble à `model.generate`, en remplissage à gauche. La fenêtre (0,5 s) est
négligeable devant un lot (des dizaines de secondes) : une partie en retard de quelques
millisecondes ne doit pas attendre tout le lot suivant. Toute génération part de
vecteurs d'entrée (`inputs_embeds`) : c'est le chemin qu'A4 utilisera pour injecter un
message latent, et le test d'équivalence le valide donc tel quel.

Décodage de LM Studio à température 0 : glouton, après la pénalité de répétition que LM
Studio applique par défaut (1,1, vérifié le 2026-10-16 : sortie par défaut identique à
`repeat_penalty` 1,1, différente de 1,0), comme llama.cpp la calcule. Ni les réglages
d'échantillonnage ni les `suppress_tokens` de generation_config.json, que llama.cpp
n'applique pas. En bf16, la composition d'un lot change les arrondis : un même prompt ne
redonne pas toujours exactement les mêmes tokens seul et en lot, comme sous le calcul par
lots de LM Studio. Le test d'équivalence mesure cet écart sur GPU.
"""

from __future__ import annotations

import gc
import queue
import threading
import time
import traceback
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, GenerationConfig, LogitsProcessor, LogitsProcessorList
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

from .gemma_format import STOP_TOKENS

# pénalité de répétition de LM Studio : valeur par défaut, et fenêtre par défaut de llama.cpp
REPEAT_PENALTY = 1.1
REPEAT_LAST_N = 64


@dataclass(frozen=True)
class Generation:
    ids: list[int]        # tokens générés, sans le prompt ni le token d'arrêt
    finish_reason: str    # "stop" (token d'arrêt émis) ou "length" (plafond atteint)


# m vecteurs d'entrée qui remplacent, à partir de l'indice donné, les plongements des
# tokens de remplissage du prompt (gemma_format.encode_with_slot) : le message latent d'A4
Slot = tuple[int, torch.Tensor]


@dataclass
class _Request:
    prompt_ids: list[int]
    max_new_tokens: int
    future: Future
    slot: Slot | None = None


class LlamaRepeatPenalty(LogitsProcessor):
    """La pénalité de répétition de llama.cpp : chaque token présent dans les `last_n`
    derniers tokens, prompt compris, voit son logit divisé par `penalty` s'il est positif,
    multiplié sinon, une fois quel que soit son nombre d'occurrences.

    La génération part de vecteurs : `input_ids` ne contient que les tokens générés. La
    fin de chaque prompt est donc donnée à la construction."""

    def __init__(self, prompt_tails: list[list[int]], penalty: float, last_n: int):
        if last_n <= 0:  # t[-0:] rendrait toute la liste ; llama.cpp désactive la pénalité à 0
            raise ValueError("la fenêtre de la pénalité doit compter au moins un token")
        self.tails = [list(t[-last_n:]) for t in prompt_tails]
        self.penalty = penalty
        self.last_n = last_n

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, -self.last_n:].tolist()  # la fenêtre seule : coût constant par pas
        for row, tail in enumerate(self.tails):
            window = (tail + generated[row])[-self.last_n:]
            if not window:
                continue
            ids = torch.tensor(sorted(set(window)), device=scores.device)
            picked = scores[row, ids]
            scores[row, ids] = torch.where(picked > 0, picked / self.penalty, picked * self.penalty)
        return scores


class HFEngine:
    def __init__(self, model, tokenizer: Tokenizer, max_batch: int = 8, wait_s: float = 0.5,
                 repeat_penalty: float = REPEAT_PENALTY, repeat_last_n: int = REPEAT_LAST_N,
                 poll_s: float = 30.0):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_batch = max_batch
        self.wait_s = wait_s
        self.repeat_penalty = repeat_penalty
        self.repeat_last_n = repeat_last_n
        self.poll_s = poll_s  # cadence à laquelle une requête vérifie que le moteur vit
        self.stop_ids = [tokenizer.token_to_id(t) for t in STOP_TOKENS]
        self.pad_id = tokenizer.token_to_id("<pad>")
        if None in self.stop_ids or self.pad_id is None:
            raise ValueError("ce tokenizer n'a pas les tokens d'arrêt ou de remplissage de gemma-4")
        self._queue: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._loop, name="hf-engine", daemon=True)
        self._worker.start()

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda", dtype=torch.bfloat16, **kwargs) -> "HFEngine":
        tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        return cls(load_text_model(model_dir, device, dtype), tokenizer, **kwargs)

    # --- tokens -------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Le texte rendu par le gabarit contient déjà <bos> : aucun token ajouté."""
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        """Tokens spéciaux compris : c'est par eux qu'on lit la pensée et l'appel."""
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    # --- génération ---------------------------------------------------------------

    def generate(self, prompt_ids: list[int], max_new_tokens: int,
                 slot: Slot | None = None) -> Generation:
        """Bloquant, sûr entre threads : la requête rejoint le prochain lot. Si le fil du
        moteur est mort (erreur CUDA persistante), lève au lieu d'attendre sans fin.
        `slot` injecte un message latent dans le prompt."""
        if slot is not None:
            start, vectors = slot
            if vectors.ndim != 2 or vectors.shape[1] != self.model.config.hidden_size:
                raise ValueError("les vecteurs doivent être de forme (m, hidden_size)")
            if start < 0 or start + len(vectors) > len(prompt_ids):
                raise ValueError("l'emplacement du message sort du prompt")
            if any(t != self.pad_id for t in prompt_ids[start:start + len(vectors)]):
                raise ValueError("l'emplacement du message ne tombe pas sur du remplissage")
            slot = (start, vectors.detach().clone())  # aucune référence au tenseur de l'appelant
        future: Future = Future()
        self._queue.put(_Request(list(prompt_ids), max_new_tokens, future, slot))
        while True:
            try:
                return future.result(timeout=self.poll_s)
            except FutureTimeout:
                if not self._worker.is_alive():
                    raise RuntimeError("le fil du moteur est mort : relancer le processus")

    def generate_batch(self, prompts: list[list[int]], max_new_tokens: int,
                       slots: list[Slot | None] | None = None) -> list[Generation]:
        """Un lot ; en cas de manque de mémoire GPU, coupé en deux et rejoué."""
        slots = slots or [None] * len(prompts)
        if len(slots) != len(prompts):
            raise ValueError("il faut autant d'emplacements (ou None) que de prompts")
        try:
            return self._run(prompts, max_new_tokens, slots)
        except torch.OutOfMemoryError as exc:
            if len(prompts) == 1:
                raise
            # le traceback garde vivants le cache et les activations de la tentative
            # ratée : on les libère, et on rejoue hors du bloc except
            traceback.clear_frames(exc.__traceback__)
        torch.cuda.empty_cache()
        half = len(prompts) // 2
        return (self.generate_batch(prompts[:half], max_new_tokens, slots[:half])
                + self.generate_batch(prompts[half:], max_new_tokens, slots[half:]))

    def _run(self, prompts: list[list[int]], max_new_tokens: int,
             slots: list[Slot | None] | None = None) -> list[Generation]:
        slots = slots or [None] * len(prompts)
        device = self.model.device
        width = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for row, p in enumerate(prompts):
            ids[row, width - len(p):] = torch.tensor(p)
            mask[row, width - len(p):] = 1
        config = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens,
                                  eos_token_id=self.stop_ids, pad_token_id=self.pad_id)
        processors = LogitsProcessorList()
        if self.repeat_penalty != 1.0 and self.repeat_last_n > 0:
            processors.append(LlamaRepeatPenalty(prompts, self.repeat_penalty, self.repeat_last_n))
        with torch.no_grad():
            embeds = self.model.get_input_embeddings()(ids.to(device))
            for row, (p, slot) in enumerate(zip(prompts, slots)):
                # La pénalité de répétition voit les <pad> de remplissage à la place du message :
                # voulu, le modèle ne génère jamais <pad>. Sous un message texte, la fenêtre
                # de 64 tokens contient au contraire des tokens du JSON reçu.
                if slot is not None:  # remplissage à gauche : le prompt commence à width - len(p)
                    start = width - len(p) + slot[0]
                    embeds[row, start:start + len(slot[1])] = slot[1].to(device, embeds.dtype)
            out = self.model.generate(inputs_embeds=embeds, attention_mask=mask.to(device),
                                      generation_config=config, logits_processor=processors)
        results = []
        for row in out.tolist():  # avec inputs_embeds seuls, `generate` ne rend que la suite
            stop = next((k for k, t in enumerate(row) if t in self.stop_ids), None)
            results.append(Generation(row, "length") if stop is None
                           else Generation(row[:stop], "stop"))
        return results

    def _loop(self):
        while True:
            batch = [self._queue.get()]
            deadline = time.monotonic() + self.wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._queue.get(timeout=remaining))
                except queue.Empty:
                    break
            try:
                outs = self.generate_batch([r.prompt_ids for r in batch],
                                           max(r.max_new_tokens for r in batch),
                                           [r.slot for r in batch])
                pairs = list(zip(batch, outs, strict=True))
            except Exception as exc:  # les requêtes échouent, pas le moteur
                # les futures gardent l'exception : sans cela, son traceback garderait
                # en mémoire la tentative ratée jusqu'au prochain passage du ramasse-miettes
                traceback.clear_frames(exc.__traceback__)
                for r in batch:
                    r.future.set_exception(exc)
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception:  # erreur CUDA persistante : le nettoyage lève à son tour
                    pass
                continue
            for r, o in pairs:
                # lot au plafond d'une autre requête : coupé comme l'aurait fait un appel seul
                if len(o.ids) >= r.max_new_tokens:
                    o = Generation(o.ids[:r.max_new_tokens], "length")
                r.future.set_result(o)


def load_text_model(model_dir: str, device: str = "cuda", dtype=torch.bfloat16):
    """La partie texte de gemma-4-12B-it, en `Gemma4UnifiedForCausalLM`.

    Le checkpoint charge un `Gemma4UnifiedForConditionalGeneration` (texte, image, son),
    dont `generate` refuse `inputs_embeds`. On garde ses modules texte (le décodeur et
    la tête) dans la classe causale texte, qui l'accepte ; les tours vision et audio sont
    libérés. Sur du texte seul, le calcul est le même (tests/test_hf_engine.py). Un poids
    texte absent du checkpoint lève : le modèle tournerait sinon à poids aléatoires."""
    full, info = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype,
                                                      output_loading_info=True)
    missing = [k for k in info["missing_keys"] if "language_model" in k or "lm_head" in k]
    if missing:
        raise ValueError(f"poids texte absents du checkpoint : {missing[:5]}")
    with torch.device("meta"):
        text = Gemma4UnifiedForCausalLM(full.config.text_config)
    text.model = full.model.language_model
    text.lm_head = full.lm_head
    text.generation_config = GenerationConfig()
    del full
    return text.to(device).eval()
