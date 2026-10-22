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
def tiny_dir(tiny_gemma_dir) -> Path:
    return tiny_gemma_dir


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
    plain = HFEngine(engine.model, engine.tokenizer, repeat_penalty=1.0)  # glouton pur
    with torch.no_grad():
        ref = engine.model.generate(input_ids=torch.tensor([prompts[0]]), do_sample=False,
                                    max_new_tokens=8, pad_token_id=engine.pad_id)
    assert plain.generate_batch([prompts[0]], 8)[0].ids == ref[0, len(prompts[0]):].tolist()


def _penalized_reference(model, prompt: list[int], n: int, penalty: float = 1.1,
                         last_n: int = 64) -> list[int]:
    """Glouton pas à pas, pénalité de llama.cpp sur les last_n derniers tokens, prompt
    compris : la référence que le moteur doit reproduire."""
    seq = list(prompt)
    with torch.no_grad():
        for _ in range(n):
            logits = model(input_ids=torch.tensor([seq]), logits_to_keep=1).logits[0, -1].clone()
            for tok in set(seq[-last_n:]):
                logits[tok] = logits[tok] / penalty if logits[tok] > 0 else logits[tok] * penalty
            seq.append(int(logits.argmax()))
    return seq[len(prompt):]


def test_the_repeat_penalty_of_lm_studio_is_applied_like_llama_cpp(engine, prompts):
    """LM Studio applique par défaut une pénalité de 1,1, même à température 0 : le moteur
    la reproduit, sur la fin du prompt puis sur les tokens générés."""
    for p in prompts:
        assert engine.generate_batch([p], 12)[0].ids == _penalized_reference(engine.model, p, 12)


def test_the_penalty_is_applied_per_row_in_a_left_padded_batch(engine, prompts):
    """Une pénalité de 0,2 favorise au lieu de pénaliser : elle change les choix du modèle
    miniature, ce qui rend la comparaison avec la référence discriminante."""
    boosted = HFEngine(engine.model, engine.tokenizer, repeat_penalty=0.2)
    plain = HFEngine(engine.model, engine.tokenizer, repeat_penalty=1.0)
    outs = boosted.generate_batch(prompts, 8)
    assert [o.ids for o in outs] == [_penalized_reference(engine.model, p, 8, penalty=0.2)
                                     for p in prompts]
    assert any(o.ids != plain.generate_batch([p], 8)[0].ids for o, p in zip(outs, prompts))


def test_the_engine_applies_the_penalty_at_each_step_with_each_prompt_tail(engine, prompts,
                                                                          monkeypatch):
    """Sur le modèle miniature, la pénalité ne change aucun choix (il ne répète jamais un
    token de sa fenêtre) : on vérifie donc qu'elle est appliquée, et le test unitaire du
    processeur vérifie son calcul."""
    from chase.llm import hf_engine
    calls = []
    real = hf_engine.LlamaRepeatPenalty.__call__

    def spy(self, input_ids, scores):
        calls.append((self.penalty, self.last_n, self.tails, tuple(input_ids.shape)))
        return real(self, input_ids, scores)

    monkeypatch.setattr(hf_engine.LlamaRepeatPenalty, "__call__", spy)
    engine.generate_batch(prompts[:2], 4)
    assert [c[3] for c in calls] == [(2, 0), (2, 1), (2, 2), (2, 3)]
    assert calls[0][:3] == (1.1, 64, [prompts[0][-64:], prompts[1][-64:]])


def test_penalty_window_mixes_the_end_of_the_prompt_and_the_generated_tokens():
    from chase.llm.hf_engine import LlamaRepeatPenalty
    proc = LlamaRepeatPenalty([[9, 3, 4]], penalty=2.0, last_n=3)
    scores = torch.tensor([[1.0, -1.0, 1.0, 2.0, -4.0, 6.0, 1.0, 1.0, 1.0, 8.0]])
    out = proc(torch.tensor([[4, 5]]), scores.clone())
    # fenêtre : (9, 3, 4) + (4, 5), puis les 3 derniers -> {4, 5} ; 9 et 3 sortent
    assert out.tolist() == [[1.0, -1.0, 1.0, 2.0, -8.0, 3.0, 1.0, 1.0, 1.0, 8.0]]


def test_a_left_padded_batch_gives_what_each_prompt_gives_alone(engine, prompts):
    alone = [engine.generate_batch([p], 8)[0] for p in prompts]
    assert engine.generate_batch(prompts, 8) == alone
    assert all(g.finish_reason == "length" and len(g.ids) == 8 for g in alone)


def test_concurrent_threads_are_batched_together(engine, prompts, monkeypatch):
    alone = [engine.generate_batch([p], 8)[0] for p in prompts]
    sizes = []
    run = engine._run
    monkeypatch.setattr(engine, "_run", lambda ps, n, slots=None: sizes.append(len(ps)) or run(ps, n, slots))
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
    monkeypatch.setattr(engine, "_run", lambda ps, n, slots=None: sizes.append(len(ps)) or run(ps, n, slots))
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

    def tight(ps, n, slots=None):
        if len(ps) > 1:
            raise torch.OutOfMemoryError("plus de place")
        return run(ps, n, slots)

    monkeypatch.setattr(engine, "_run", tight)
    assert engine.generate_batch(prompts, 4) == alone


def test_out_of_memory_frees_the_failed_attempt_before_replaying(engine, prompts, monkeypatch):
    """Rejouer dans le bloc except garderait vivants, par le traceback, le cache et les
    activations de la tentative ratée : sur GPU, le rejeu referait un manque de mémoire."""
    failed = []
    run = engine._run

    class Cache:  # tient la place du cache KV de la tentative ratée
        pass

    def tight(ps, n, slots=None):
        if len(ps) > 1:
            cache = Cache()
            failed.append(weakref.ref(cache))
            raise torch.OutOfMemoryError("plus de place")
        assert all(ref() is None for ref in failed), "tentative ratée encore en mémoire"
        return run(ps, n, slots)

    monkeypatch.setattr(engine, "_run", tight)
    gc.disable()  # seul le décompte des références doit libérer la tentative
    try:
        assert len(engine.generate_batch(prompts, 2)) == 3
    finally:
        gc.enable()


def test_a_failing_batch_fails_its_requests_not_the_engine(engine, prompts, monkeypatch):
    monkeypatch.setattr(engine, "_run", lambda ps, n, slots=None: (_ for _ in ()).throw(RuntimeError("panne")))
    with pytest.raises(RuntimeError, match="panne"):
        engine.generate(prompts[0], 2)
    monkeypatch.undo()
    assert len(engine.generate(prompts[0], 2).ids) == 2


def test_a_persistent_cuda_error_does_not_kill_the_engine(engine, prompts, monkeypatch):
    """Après une erreur CUDA persistante, le nettoyage lève à son tour : le fil du moteur
    doit survivre, et la requête suivante ne pas rester bloquée."""
    cleaned = threading.Event()

    def sticky():
        cleaned.set()
        raise RuntimeError("CUDA error: illegal memory access")

    monkeypatch.setattr(engine, "_run", lambda ps, n, slots=None: (_ for _ in ()).throw(RuntimeError("panne")))
    monkeypatch.setattr(torch.cuda, "empty_cache", sticky)
    with pytest.raises(RuntimeError, match="panne"):
        engine.generate(prompts[0], 2)
    assert cleaned.wait(5)
    engine._worker.join(0.5)  # un fil qui doit mourir a le temps de mourir
    monkeypatch.undo()
    assert engine._worker.is_alive()
    assert len(engine.generate(prompts[0], 2).ids) == 2


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_dead_engine_makes_requests_fail_instead_of_hang(engine, prompts, monkeypatch):
    dead = HFEngine(engine.model, engine.tokenizer, poll_s=0.1)
    monkeypatch.setattr(dead, "generate_batch", lambda ps, n, slots=None: (_ for _ in ()).throw(SystemExit()))
    with pytest.raises(RuntimeError, match="fil du moteur est mort"):
        dead.generate(prompts[0], 2)


def test_a_text_weight_missing_from_the_checkpoint_is_refused(tiny_dir, tmp_path):
    from safetensors.torch import load_file, save_file
    from chase.llm.hf_engine import load_text_model
    for name in os.listdir(tiny_dir):
        shutil.copy(tiny_dir / name, tmp_path)
    weights = load_file(str(tiny_dir / "model.safetensors"))
    del weights["model.language_model.layers.0.input_layernorm.weight"]
    save_file(weights, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="poids texte absents"):
        load_text_model(str(tmp_path), device="cpu", dtype=torch.float32)


# --- message latent (sous-projet 2) --------------------------------------------

def test_injected_vectors_take_the_place_of_the_filler_tokens(engine, prompts):
    """Injecter les plongements des vrais tokens à leur place redonne la génération du
    prompt d'origine, seul et dans un lot remplissage à gauche."""
    p = prompts[0]
    start, m = 1000, 32  # hors de la fenêtre de la pénalité (64 derniers tokens du prompt)
    vectors = engine.model.get_input_embeddings()(torch.tensor(p[start:start + m])).detach()
    holed = p[:start] + [engine.pad_id] * m + p[start + m:]
    alone = engine.generate_batch([p], 6)[0]
    assert engine.generate_batch([holed], 6)[0] != alone  # sans injection, le trou change tout
    assert engine.generate_batch([holed], 6, [(start, vectors)])[0] == alone
    outs = engine.generate_batch([prompts[2], holed], 6, [None, (start, vectors)])
    assert outs[1] == alone


def test_the_injected_vectors_change_the_generation(engine, prompts):
    p = prompts[0]
    start, m = len(p) - 40, 32
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(m, engine.model.config.hidden_size, generator=g) * 50
    holed = p[:start] + [engine.pad_id] * m + p[start + m:]
    assert engine.generate_batch([holed], 6, [(start, noise)])[0] != engine.generate_batch([holed], 6)[0]


def test_a_slot_outside_the_prompt_is_refused(engine, prompts):
    with pytest.raises(ValueError, match="emplacement"):
        engine.generate(prompts[0][:10], 2, slot=(5, torch.zeros(8, engine.model.config.hidden_size)))


def test_one_dimensional_vectors_are_refused(engine, prompts):
    p = prompts[0]
    holed = p[:100] + [engine.pad_id] * 4 + p[104:]
    with pytest.raises(ValueError, match="vecteurs"):
        engine.generate(holed, 2, slot=(100, torch.zeros(engine.model.config.hidden_size)))


def test_vectors_of_the_wrong_width_are_refused(engine, prompts):
    p = prompts[0]
    holed = p[:100] + [engine.pad_id] * 4 + p[104:]
    with pytest.raises(ValueError, match="vecteurs"):
        engine.generate(holed, 2, slot=(100, torch.zeros(4, engine.model.config.hidden_size + 1)))


def test_a_slot_not_on_filler_tokens_is_refused(engine, prompts):
    p = prompts[0]
    holed = p[:100] + [engine.pad_id] * 4 + p[104:]
    with pytest.raises(ValueError, match="emplacement"):
        engine.generate(holed, 2, slot=(101, torch.zeros(4, engine.model.config.hidden_size)))


def test_slots_must_match_the_prompts_in_number(engine, prompts):
    with pytest.raises(ValueError, match="emplacements"):
        engine.generate_batch(prompts[:2], 2, [None])


def test_slots_follow_their_requests_when_a_batch_is_split(engine, prompts, monkeypatch):
    p = prompts[0]
    start, m = 1000, 32  # hors de la fenêtre de la pénalité (64 derniers tokens du prompt)
    vectors = engine.model.get_input_embeddings()(torch.tensor(p[start:start + m])).detach()
    holed = p[:start] + [engine.pad_id] * m + p[start + m:]
    alone = [engine.generate_batch([q], 4)[0] for q in (prompts[1], p)]
    run = engine._run

    def tight(ps, n, slots=None):
        if len(ps) > 1:
            raise torch.OutOfMemoryError("plus de place")
        return run(ps, n, slots)

    monkeypatch.setattr(engine, "_run", tight)
    assert engine.generate_batch([prompts[1], holed], 4, [None, (start, vectors)]) == alone
