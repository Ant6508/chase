"""Tests du moteur transformers (chase/llm/hf_engine.py) sur un gemma-4 miniature : la
vraie config de gemma-4-12B-it rétrécie (6 couches, largeur 64), poids aléatoires, sur
CPU. Le test ne dit rien de la qualité ; il vérifie le chemin de calcul. Il tourne en fp32 :
en bf16, un lot ne redonne pas exactement les tokens d'un appel seul (arrondis des noyaux
masqués), et c'est le test d'équivalence qui mesure cet écart, sur GPU.

Sautés sans torch et transformers (requirements-a4.txt), ou sans GEMMA4_HF_DIR : un
dossier qui contient config.json et tokenizer.json de google/gemma-4-12B-it.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import threading
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
HF_DIR = os.environ.get("GEMMA4_HF_DIR")
if not HF_DIR or not (Path(HF_DIR) / "config.json").exists():
    pytest.skip("GEMMA4_HF_DIR (config.json, tokenizer.json de gemma-4-12B-it) absent",
                allow_module_level=True)

from chase.llm import gemma_format as gf  # noqa: E402
from chase.llm.hf_engine import Generation, HFEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A2_TRACE = ROOT / "results" / "jalon2_a2" / "trace"


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    cfg = json.loads((Path(HF_DIR) / "config.json").read_text(encoding="utf-8"))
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
    shutil.copy(Path(HF_DIR) / "tokenizer.json", out)
    return out


@pytest.fixture(scope="module")
def engine(tiny_dir) -> HFEngine:
    return HFEngine.load(str(tiny_dir), device="cpu", dtype=torch.float32, max_batch=4)


@pytest.fixture(scope="module")
def prompts(engine) -> list[list[int]]:
    """Trois vrais prompts d'A2, de longueurs différentes (1 560, 1 584 et 1 802 tokens)."""
    system = (A2_TRACE / "system_prompt.txt").read_text(encoding="utf-8")
    tools = json.loads((A2_TRACE / "tools.json").read_text(encoding="utf-8"))
    lines = (A2_TRACE / "seed_3.jsonl").read_text(encoding="utf-8").splitlines()[:3]
    return [engine.encode(gf.render_prompt(system, json.loads(l)["user_prompt"], tools))
            for l in lines]


def test_prompts_have_the_length_lm_studio_counted(prompts):
    assert [len(p) for p in prompts] == [1560, 1584, 1802]


def test_text_model_computes_like_the_full_checkpoint(tiny_dir, engine, prompts):
    full = transformers.AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval()
    x = torch.tensor([prompts[0][:200]])
    whole = torch.tensor([prompts[0]])  # 1 560 tokens : au-delà de la fenêtre glissante (1 024)
    with torch.no_grad():
        assert torch.equal(full(input_ids=x).logits, engine.model(input_ids=x).logits)
        assert torch.equal(full(input_ids=whole, logits_to_keep=1).logits,
                           engine.model(input_ids=whole, logits_to_keep=1).logits)


def test_text_model_has_no_meta_tensor_and_keeps_its_tied_head(engine):
    tensors = list(engine.model.parameters()) + list(engine.model.buffers())
    assert all(t.device.type != "meta" for t in tensors)
    assert engine.model.lm_head.weight is engine.model.model.embed_tokens.weight


def test_generation_from_embeddings_equals_generation_from_ids(engine, prompts):
    with torch.no_grad():
        ref = engine.model.generate(input_ids=torch.tensor([prompts[0]]), do_sample=False,
                                    max_new_tokens=8, pad_token_id=engine.pad_id)
    assert engine.generate_batch([prompts[0]], 8)[0].ids == ref[0, len(prompts[0]):].tolist()


def test_a_left_padded_batch_gives_what_each_prompt_gives_alone(engine, prompts):
    alone = [engine.generate_batch([p], 8)[0] for p in prompts]
    assert engine.generate_batch(prompts, 8) == alone
    assert all(g.finish_reason == "length" and len(g.ids) == 8 for g in alone)


def test_concurrent_threads_are_batched_together(engine, prompts, monkeypatch):
    alone = [engine.generate_batch([p], 8)[0] for p in prompts]
    sizes = []
    run = engine._run
    monkeypatch.setattr(engine, "_run", lambda ps, n: sizes.append(len(ps)) or run(ps, n))
    results = [None] * 3
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, engine.generate(prompts[i], 8)))
               for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == alone
    assert sizes == [3]


def test_each_request_keeps_its_own_token_budget(engine, prompts, monkeypatch):
    sizes = []
    run = engine._run
    monkeypatch.setattr(engine, "_run", lambda ps, n: sizes.append(len(ps)) or run(ps, n))
    results = [None] * 2
    threads = [threading.Thread(target=lambda i=i, n=n: results.__setitem__(i, engine.generate(prompts[i], n)))
               for i, n in ((0, 3), (1, 8))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sizes == [2]  # un seul lot, au plafond de la plus longue
    assert [len(r.ids) for r in results] == [3, 8]
    assert results[0].finish_reason == "length"


def test_generation_stops_at_the_first_stop_token(engine, monkeypatch):
    stop = engine.stop_ids[1]  # <|tool_response>
    out = torch.tensor([[11, 12, stop, engine.pad_id], [21, 22, 23, 24]])
    monkeypatch.setattr(engine.model, "generate", lambda **kw: out)
    assert engine._run([[5, 6], [7]], 4) == [Generation([11, 12], "stop"),
                                             Generation([21, 22, 23, 24], "length")]


def test_out_of_memory_splits_the_batch_and_replays_it(engine, prompts, monkeypatch):
    alone = [engine.generate_batch([p], 4)[0] for p in prompts]
    run = engine._run

    def tight(ps, n):
        if len(ps) > 1:
            raise torch.OutOfMemoryError("plus de place")
        return run(ps, n)

    monkeypatch.setattr(engine, "_run", tight)
    assert engine.generate_batch(prompts, 4) == alone


def test_out_of_memory_frees_the_failed_attempt_before_replaying(engine, prompts, monkeypatch):
    """Rejouer dans le bloc except garderait vivants, par le traceback, le cache et les
    activations de la tentative ratée : sur GPU, le rejeu referait un manque de mémoire."""
    failed = []
    run = engine._run

    class Cache:  # tient la place du cache KV de la tentative ratée
        pass

    def tight(ps, n):
        if len(ps) > 1:
            cache = Cache()
            failed.append(weakref.ref(cache))
            raise torch.OutOfMemoryError("plus de place")
        assert all(ref() is None for ref in failed), "tentative ratée encore en mémoire"
        return run(ps, n)

    monkeypatch.setattr(engine, "_run", tight)
    gc.disable()  # seul le décompte des références doit libérer la tentative
    try:
        assert len(engine.generate_batch(prompts, 2)) == 3
    finally:
        gc.enable()


def test_a_failing_batch_fails_its_requests_not_the_engine(engine, prompts, monkeypatch):
    monkeypatch.setattr(engine, "_run", lambda ps, n: (_ for _ in ()).throw(RuntimeError("panne")))
    with pytest.raises(RuntimeError, match="panne"):
        engine.generate(prompts[0], 2)
    monkeypatch.undo()
    assert len(engine.generate(prompts[0], 2).ids) == 2
