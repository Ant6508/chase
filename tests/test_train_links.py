"""Tests de l'entraînement des liens (scripts/train_links.py) sur le gemma-4 miniature, en
fp32 sur CPU, avec de vraies décisions d'A2. Le test ne dit rien de la qualité : il vérifie
que les pertes baissent sur ce qu'on apprend par cœur, et les fichiers, le choix du
meilleur lien et la reprise. Sautés sans torch, transformers ou GEMMA4_HF_DIR."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from chase.llm import links as lk  # noqa: E402
from chase.llm.gemma_format import render_prompt  # noqa: E402
from chase.llm.latent import inner_loss  # noqa: E402
from scripts import a4_data, train_links  # noqa: E402
from scripts.equivalence import read_trace  # noqa: E402

A2_TRACE = Path(__file__).resolve().parents[1] / "results" / "jalon2_a2" / "trace"


@pytest.fixture(scope="module")
def setup(tiny_gemma_dir):
    from tokenizers import Tokenizer

    from chase.llm.latent import load_frozen
    system, tools, records = read_trace(str(A2_TRACE))
    model = load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)
    tokenizer = Tokenizer.from_file(str(tiny_gemma_dir / "tokenizer.json"))
    # les deux exemples aux réponses les plus courtes de la seed 0 : des tests rapides
    examples = sorted((e for e in a4_data.pairs(records) if e["seed"] == 0),
                      key=lambda e: len(e["receiver_turn"]["thinking"]))[:2]
    return model, tokenizer, system, tools, records, examples


def test_the_plan_is_fixed_by_the_seed_and_draws_every_length():
    train = [{"id": str(k)} for k in range(400)]
    a, b = train_links.plan(train, 2, seed=0), train_links.plan(train, 2, seed=0)
    assert [(e["id"], m) for e, m in a] == [(e["id"], m) for e, m in b]
    assert len(a) == 800 and Counter(e["id"] for e, _ in a) == Counter({str(k): 2 for k in range(400)})
    assert set(Counter(m for _, m in a)) == set(train_links.LENGTHS)


def test_inner_link_learns_and_is_saved(setup, tmp_path):
    model, tokenizer, system, tools, records, _ = setup
    one = [r for r in records if not r["fallback"]][:1]
    encode = train_links._encoder(tokenizer)
    prompt = encode(render_prompt(system, one[0]["user_prompt"], tools))
    ids = prompt + encode(a4_data.turn(one[0])[0])
    torch.manual_seed(0)
    before = inner_loss(model, lk.Adapter(model.config.hidden_size), ids, len(prompt))[1]
    # un ancien lien externe, qui n'irait plus avec le nouveau lien interne
    (tmp_path / "outer.pt").write_bytes(b"ancien")
    (tmp_path / "outer_checkpoint.pt").write_bytes(b"ancien")
    (tmp_path / "links.json").write_text(json.dumps({"outer": {"best": None}}), encoding="utf-8")
    meta = train_links.train_inner(model, tokenizer, system, tools, one * 30, one, str(tmp_path))
    assert meta["val_cos_distance"] < before
    assert (tmp_path / "inner" / "adapter.pt").exists()
    assert not (tmp_path / "outer.pt").exists() and not (tmp_path / "outer_checkpoint.pt").exists()
    saved = json.loads((tmp_path / "links.json").read_text(encoding="utf-8"))
    assert set(saved) == {"inner"} and saved["inner"]["steps"] == 30
    assert not list(tmp_path.rglob("*.tmp"))


def test_the_inner_validation_is_a_fixed_draw_of_200_decisions(setup):
    records = setup[4]
    val = a4_data.turns(records, {24, 25, 26, 27, 28, 29})
    a, b = train_links.inner_val(val), train_links.inner_val(val)
    assert a == b and len(a) == 200 and a != val[:200]


def _outer_setup(setup, tmp_path):
    model, tokenizer, system, tools, _, examples = setup
    torch.manual_seed(0)
    lk.save_inner(lk.Adapter(model.config.hidden_size), str(tmp_path))
    with torch.no_grad():
        cache = {e["id"]: torch.randn(a4_data.STATES, model.config.hidden_size).to(torch.bfloat16)
                 for e in examples}
    return model, tokenizer, system, tools, examples, cache


def test_outer_link_learns_and_keeps_the_best(setup, tmp_path):
    model, tokenizer, system, tools, examples, cache = _outer_setup(setup, tmp_path)
    encode = train_links._encoder(tokenizer)
    inner = lk.load_inner(str(tmp_path), model.config.hidden_size)
    fresh = lk.CrossModelAdapter(model.config.hidden_size, model.config.hidden_size)
    filler = tokenizer.token_to_id("<pad>")
    before = train_links.evaluate(model, encode, system, tools, examples, cache, inner, fresh, 32, filler)
    meta = train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                   str(tmp_path), epochs=6, eval_every=4, lengths=(32,))
    assert meta["best"]["val_ce"] < before
    assert meta["best"]["val_ce"] == min(h["val_ce"] for h in meta["history"])
    assert meta["fingerprint"] == lk.fingerprint(str(tmp_path))
    assert meta["betas"] == [0.9, 0.95] and meta["eval_every"] == 4 and meta["wall_s"] > 0
    best = lk.load_outer(str(tmp_path), model.config.hidden_size)
    got = train_links.evaluate(model, encode, system, tools, examples, cache, inner, best, 32, filler)
    assert got == pytest.approx(meta["best"]["val_ce"], rel=1e-5)
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_cut_run_resumes_exactly_where_a_full_run_goes(setup, tmp_path, monkeypatch, capsys):
    model, tokenizer, system, tools, examples, cache = _outer_setup(setup, tmp_path / "coupée")
    _outer_setup(setup, tmp_path / "entière")  # le même lien interne (même graine)
    kwargs = dict(epochs=3, eval_every=100, lengths=(8, 32))
    real, calls = train_links.evaluate, []

    def cut(*args, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("pod coupé")
        return real(*args, **kw)

    monkeypatch.setattr(train_links, "evaluate", cut)
    torch.manual_seed(1)
    with pytest.raises(RuntimeError, match="pod coupé"):
        train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                str(tmp_path / "coupée"), **kwargs)
    monkeypatch.setattr(train_links, "evaluate", real)
    capsys.readouterr()
    resumed = train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                      str(tmp_path / "coupée"), **kwargs)
    assert "reprise après 4 exemples" in capsys.readouterr().out
    torch.manual_seed(1)
    full = train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                   str(tmp_path / "entière"), **kwargs)
    assert [h["examples"] for h in resumed["history"]] == [h["examples"] for h in full["history"]]
    for a, b in zip(resumed["history"], full["history"]):
        assert a["val_ce"] == pytest.approx(b["val_ce"], abs=1e-6)
    wa = torch.load(tmp_path / "coupée" / "outer.pt")
    wb = torch.load(tmp_path / "entière" / "outer.pt")
    assert all(torch.allclose(wa[k], wb[k], atol=1e-6) for k in wb)


def test_the_best_link_is_kept_and_the_run_stops_after_two_measures_without_progress(
        setup, tmp_path, monkeypatch):
    model, tokenizer, system, tools, examples, cache = _outer_setup(setup, tmp_path)
    scores, seen = iter([3.0, 2.0, 2.5, 2.6, 1.0, 1.0]), []

    def scripted(model, encode, system, tools, val, cache, inner, outer, m, filler):
        seen.append({k: v.clone() for k, v in outer.state_dict().items()})
        return next(scores)

    monkeypatch.setattr(train_links, "evaluate", scripted)
    meta = train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                   str(tmp_path), epochs=6, eval_every=100, lengths=(32,))
    assert [h["val_ce"] for h in meta["history"]] == [3.0, 2.0, 2.5, 2.6]
    assert meta["best"] == {"examples": 4, "val_ce": 2.0}
    assert meta["examples_seen"] == 8 and meta["stopped_early"]
    saved = torch.load(tmp_path / "outer.pt")
    assert all(torch.equal(saved[k], seen[1][k]) for k in saved)
    assert not all(torch.equal(saved[k], seen[3][k]) for k in saved)


def test_the_scheduler_counts_the_steps_of_odd_boundaries(setup, tmp_path, monkeypatch):
    model, tokenizer, system, tools, examples, cache = _outer_setup(setup, tmp_path)
    train = examples + [{**examples[0], "id": "copie"}]
    cache["copie"] = cache[examples[0]["id"]]
    # 3 exemples, 2 passes, 2 exemples par pas : pas après 2, 3 (fin de passe), 5, 6
    assert train_links.optimizer_steps(6, {3, 6}, 2) == 4
    assert train_links.eval_points(6, [3, 6], 100) == {3, 6}
    monkeypatch.setattr(train_links, "evaluate", lambda *a, **k: 1.0)
    train_links.train_outer(model, tokenizer, system, tools, train, examples, cache, str(tmp_path),
                            epochs=2, eval_every=100, lengths=(8,))
    saved = torch.load(tmp_path / "outer_checkpoint.pt", weights_only=False)
    assert saved["sched"]["last_epoch"] == 4 and saved["config"]["opt_steps"] == 4


def test_periodic_measures_too_close_to_a_pass_end_are_skipped():
    # passes de 2 104 exemples : 2 000 et 4 000 tombent à moins de 500 d'une fin de passe
    assert train_links.eval_points(4208, [2104, 4208], 1000) == {1000, 2104, 3000, 4208}


def test_a_trial_checkpoint_is_refused_by_a_real_run(setup, tmp_path, monkeypatch):
    model, tokenizer, system, tools, examples, cache = _outer_setup(setup, tmp_path)
    monkeypatch.setattr(train_links, "evaluate", lambda *a, **k: 1.0)
    train_links.train_outer(model, tokenizer, system, tools, examples[:1], examples[:1], cache,
                            str(tmp_path), epochs=1, eval_every=1, lengths=(8,))
    with pytest.raises(SystemExit, match="autre configuration"):
        train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                str(tmp_path), epochs=1, eval_every=1, lengths=(8,))


def test_main_checks_its_inputs_before_loading_the_model(setup, tmp_path, monkeypatch):
    *_, examples = setup
    path = tmp_path / "examples.jsonl"
    path.write_text("".join(json.dumps({**e, "split": s}) + "\n" for e, s in zip(examples, ("train", "val"))),
                    encoding="utf-8")
    (tmp_path / "cache").mkdir()

    def forbidden(*a, **k):
        raise AssertionError("le modèle ne doit pas être chargé")

    monkeypatch.setattr(train_links, "load_frozen", forbidden)
    base = ["outer", "--examples", str(path), "--trace", str(A2_TRACE), "--cache", str(tmp_path / "cache"),
            "--links", str(tmp_path / "links")]
    with pytest.raises(SystemExit, match="cache"):
        train_links.main(base)
    with pytest.raises(SystemExit):
        train_links.main(base + ["--eval-every", "0"])
