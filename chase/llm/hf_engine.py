"""Moteur transformers d'A4 : une copie de gemma-4-12B-it, des lots formés à la volée.

Les threads des parties (run_llm --concurrency) appellent `generate` en même temps ;
un fil de travail réunit les requêtes arrivées dans une courte fenêtre et les passe
ensemble à `model.generate`, en remplissage à gauche. La fenêtre (0,5 s) est
négligeable devant un lot (des dizaines de secondes) : une partie en retard de quelques
millisecondes ne doit pas attendre tout le lot suivant. Toute génération part de
vecteurs d'entrée (`inputs_embeds`) : c'est le chemin qu'A4 utilisera pour injecter un
message latent, et le test d'équivalence le valide donc tel quel.

Décodage glouton (température 0, comme LM Studio), sans les réglages d'échantillonnage
ni les `suppress_tokens` de generation_config.json, que llama.cpp n'applique pas.
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, GenerationConfig
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

from .gemma_format import STOP_TOKENS


@dataclass(frozen=True)
class Generation:
    ids: list[int]        # tokens générés, sans le prompt ni le token d'arrêt
    finish_reason: str    # "stop" (token d'arrêt émis) ou "length" (plafond atteint)


@dataclass
class _Request:
    prompt_ids: list[int]
    max_new_tokens: int
    future: Future


class HFEngine:
    def __init__(self, model, tokenizer: Tokenizer, max_batch: int = 8, wait_s: float = 0.5):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_batch = max_batch
        self.wait_s = wait_s
        self.stop_ids = [tokenizer.token_to_id(t) for t in STOP_TOKENS]
        self.pad_id = tokenizer.token_to_id("<pad>")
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

    def generate(self, prompt_ids: list[int], max_new_tokens: int) -> Generation:
        """Bloquant, sûr entre threads : la requête rejoint le prochain lot."""
        future: Future = Future()
        self._queue.put(_Request(list(prompt_ids), max_new_tokens, future))
        return future.result()

    def generate_batch(self, prompts: list[list[int]], max_new_tokens: int) -> list[Generation]:
        """Un lot ; en cas de manque de mémoire GPU, coupé en deux et rejoué."""
        try:
            return self._run(prompts, max_new_tokens)
        except torch.OutOfMemoryError:
            if len(prompts) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(prompts) // 2
            return (self.generate_batch(prompts[:half], max_new_tokens)
                    + self.generate_batch(prompts[half:], max_new_tokens))

    def _run(self, prompts: list[list[int]], max_new_tokens: int) -> list[Generation]:
        device = self.model.device
        width = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for row, p in enumerate(prompts):
            ids[row, width - len(p):] = torch.tensor(p)
            mask[row, width - len(p):] = 1
        config = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens,
                                  eos_token_id=self.stop_ids, pad_token_id=self.pad_id)
        with torch.no_grad():
            embeds = self.model.get_input_embeddings()(ids.to(device))
            out = self.model.generate(inputs_embeds=embeds, attention_mask=mask.to(device),
                                      generation_config=config)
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
                                           max(r.max_new_tokens for r in batch))
            except Exception as exc:  # la requête échoue, pas le moteur
                for r in batch:
                    r.future.set_exception(exc)
                continue
            for r, o in zip(batch, outs):
                if len(o.ids) > r.max_new_tokens:  # lot au plafond d'une autre requête
                    o = Generation(o.ids[:r.max_new_tokens], "length")
                r.future.set_result(o)


def load_text_model(model_dir: str, device: str = "cuda", dtype=torch.bfloat16):
    """La partie texte de gemma-4-12B-it, en `Gemma4UnifiedForCausalLM`.

    Le checkpoint charge un `Gemma4UnifiedForConditionalGeneration` (texte, image, son),
    dont `generate` refuse `inputs_embeds`. On garde ses modules texte (le décodeur et
    la tête) dans la classe causale texte, qui l'accepte ; les tours vision et audio sont
    libérés. Sur du texte seul, le calcul est le même (tests/test_hf_engine.py)."""
    full = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    with torch.device("meta"):
        text = Gemma4UnifiedForCausalLM(full.config.text_config)
    text.model = full.model.language_model
    text.lm_head = full.lm_head
    text.generation_config = GenerationConfig()
    del full
    return text.to(device).eval()
