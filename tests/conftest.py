"""Configuration commune des tests : aucun test ne télécharge le tokenizer de gemma-4."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from chase.llm import message


class _Encoding:
    def __init__(self, ids):
        self.ids = ids


class CharTokenizer:
    """Un token par caractère : déterministe et hors ligne."""

    def encode(self, text, add_special_tokens=True):
        return _Encoding(list(text))


@pytest.fixture(autouse=True)
def offline_tokenizer(monkeypatch):
    monkeypatch.setattr(message, "_tokenizer", CharTokenizer())


@pytest.fixture(scope="session")
def tiny_gemma_dir(tmp_path_factory) -> Path:
    """Un gemma-4 miniature à poids aléatoires, pour les tests sur CPU : la vraie config de
    gemma-4-12B-it rétrécie (6 couches, largeur 64) et son vrai tokenizer. Sauté sans torch
    et transformers (requirements-a4.txt), ou sans GEMMA4_HF_DIR : un dossier qui contient
    config.json et tokenizer.json de google/gemma-4-12B-it."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    hf_dir = os.environ.get("GEMMA4_HF_DIR")
    if not hf_dir or not (Path(hf_dir) / "config.json").exists():
        pytest.skip("GEMMA4_HF_DIR (config.json, tokenizer.json de gemma-4-12B-it) absent")
    cfg = json.loads((Path(hf_dir) / "config.json").read_text(encoding="utf-8"))
    text = cfg["text_config"]
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                layer_types=text["layer_types"][:6], num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, global_head_dim=64)
    cfg["vision_config"].update(mm_embed_dim=64, output_proj_dims=64)
    cfg["audio_config"].update(hidden_size=32, audio_embed_dim=32, output_proj_dims=64)
    out = tmp_path_factory.mktemp("tiny_gemma4")
    (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(transformers.AutoConfig.from_pretrained(out))
    model.save_pretrained(out)
    shutil.copy(Path(hf_dir) / "tokenizer.json", out)
    return out
