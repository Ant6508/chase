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
    meta = train_links.train_inner(model, tokenizer, system, tools, one * 30, one, str(tmp_path))
    assert meta["val_cosine"] < before
    assert (tmp_path / "inner" / "adapter.pt").exists()
    assert json.loads((tmp_path / "links.json").read_text(encoding="utf-8"))["inner"]["steps"] == 30


def test_outer_link_learns_keeps_the_best_and_resumes(setup, tmp_path, capsys):
    model, tokenizer, system, tools, _, examples = setup
    torch.manual_seed(0)
    lk.save_inner(lk.Adapter(model.config.hidden_size), str(tmp_path))
    with torch.no_grad():
        cache = {e["id"]: torch.randn(a4_data.STATES, model.config.hidden_size).to(torch.bfloat16)
                 for e in examples}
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
    best = lk.load_outer(str(tmp_path), model.config.hidden_size)
    got = train_links.evaluate(model, encode, system, tools, examples, cache, inner, best, 32, filler)
    assert got == pytest.approx(meta["best"]["val_ce"], rel=1e-5)
    capsys.readouterr()
    again = train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                    str(tmp_path), epochs=6, eval_every=4, lengths=(32,))
    assert "reprise après" in capsys.readouterr().out
    assert again["history"] == meta["history"]
