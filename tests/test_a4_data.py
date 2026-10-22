"""Tests des données maîtres d'A4 (scripts/a4_data.py) sur la trace d'A2 versionnée.

Les tests de tokens utilisent le vrai tokenizer de gemma-4 (GEMMA4_HF_DIR), et ceux du
cache le gemma-4 miniature : sautés sans eux."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from chase.llm.prompts import LATENT_SLOT, NO_MESSAGE, with_message
from scripts import a4_data
from scripts.equivalence import read_trace

ROOT = Path(__file__).resolve().parents[1]
A2_TRACE = ROOT / "results" / "jalon2_a2" / "trace"
EQUIVALENCE = ROOT / "results" / "jalon3_a4_equivalence"
HF_DIR = os.environ.get("GEMMA4_HF_DIR")
needs_tokenizer = pytest.mark.skipif(not HF_DIR or not (Path(HF_DIR) / "tokenizer.json").exists(),
                                     reason="GEMMA4_HF_DIR (tokenizer.json de gemma-4-12B-it) absent")


@pytest.fixture(scope="module")
def a2():
    return read_trace(str(A2_TRACE))


@pytest.fixture(scope="module")
def examples(a2):
    return a4_data.pairs(a2[2])


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(HF_DIR) / "tokenizer.json"))


def test_a2_gives_2536_pairs_split_by_seed(examples):
    assert len(examples) == 2536
    val = {e["seed"] for e in examples if e["split"] == "val"}
    assert val == set(range(24, 30))
    assert sum(e["split"] == "train" for e in examples) == 2104
    assert len({e["id"] for e in examples}) == len(examples)


def test_a_pair_is_the_sender_turn_and_the_receiver_answer_one_step_later(a2, examples):
    by = {(r["seed"], r["step"], r["pursuer"]): r for r in a2[2]}
    e = examples[100]
    sender = by[(e["seed"], e["step"] - 1, 1 - e["receiver"])]
    receiver = by[(e["seed"], e["step"], e["receiver"])]
    assert e["sender"]["thinking"] == sender["thinking"]
    assert e["receiver_turn"]["raw_arguments"] == receiver["raw_arguments"]
    assert e["message"] == sender["message_out"] == receiver["message_in"]
    assert e["receiver_turn"]["user_prompt"].endswith(e["message"])


def test_pairs_skip_fallbacks_and_missing_messages():
    def rec(step, pursuer, fallback=False, out='{"moi":"K1"}', inbox=None):
        return {"seed": 0, "step": step, "pursuer": pursuer, "fallback": fallback,
                "message_out": out, "message_in": inbox, "user_prompt": "", "thinking": "",
                "raw_arguments": "{}", "move": "STAY"}
    records = [rec(0, 0), rec(0, 1, fallback=True, out=None),
               rec(1, 0, inbox=None), rec(1, 1, inbox='{"moi":"K1"}'),
               rec(2, 0, fallback=True, inbox='{"moi":"K1"}'), rec(2, 1, inbox='{"moi":"K1"}')]
    assert [e["id"] for e in a4_data.pairs(records, val_seeds=0)] == ["0-1-1", "0-2-1"]


def test_a_message_that_does_not_match_the_sender_is_refused():
    base = {"seed": 0, "pursuer": 0, "fallback": False, "user_prompt": "", "thinking": "",
            "raw_arguments": "{}", "move": "STAY", "message_in": None}
    records = [{**base, "step": 0, "message_out": '{"moi":"K1"}'},
               {**base, "step": 1, "pursuer": 1, "message_out": None, "message_in": '{"moi":"K2"}'}]
    with pytest.raises(ValueError, match="message reçu"):
        a4_data.pairs(records, val_seeds=0)


@pytest.mark.parametrize("sender", [None, {"fallback": True}, {"message_out": None}])
def test_a_received_message_without_a_sender_message_is_refused(sender):
    base = {"seed": 0, "pursuer": 0, "fallback": False, "user_prompt": "", "thinking": "",
            "raw_arguments": "{}", "move": "STAY", "message_in": None, "message_out": '{"moi":"K1"}'}
    records = [{**base, "step": 1, "pursuer": 1, "message_in": '{"moi":"K1"}'}]
    if sender is not None:
        records.append({**base, "step": 0, **sender})
    with pytest.raises(ValueError, match="aucun message émis"):
        a4_data.pairs(records, val_seeds=0)


def test_the_split_needs_more_seeds_than_the_validation_takes():
    records = [{"seed": s} for s in range(6)]
    with pytest.raises(ValueError, match="seeds"):
        a4_data.split_seeds(records)
    assert a4_data.split_seeds(records, val_seeds=0) == (set(range(6)), set())
    assert a4_data.split_seeds(records + [{"seed": 6}]) == ({0}, set(range(1, 7)))


def test_receiver_prompt_with_the_latent_slot_keeps_fillers_in_place(a2, examples):
    system, tools, _ = a2
    e = examples[0]
    encode = lambda t: [ord(c) for c in t]  # noqa: E731
    user = with_message(e["receiver_turn"]["user_prompt"], None, latent=True)
    ids, start, target = a4_data.receiver_tokens(encode, system, tools, user, e["receiver_turn"], 32, 0)
    assert ids[start:start + 32] == [0] * 32 and 0 not in ids[:start]
    assert "".join(map(chr, target)) == a4_data.turn(e["receiver_turn"])[0]
    none = with_message(e["receiver_turn"]["user_prompt"], None)
    ids_n, start_n, _ = a4_data.receiver_tokens(encode, system, tools, none, e["receiver_turn"])
    assert start_n is None and NO_MESSAGE in "".join(map(chr, ids_n)) and LATENT_SLOT not in none


def test_turns_are_the_played_decisions_of_the_given_seeds(a2):
    got = a4_data.turns(a2[2], {0, 1})
    assert {r["seed"] for r in got} == {0, 1}
    assert not any(r["fallback"] for r in got)


def test_the_summary_of_a2_averages_the_thinking_of_played_decisions_only():
    """Captures et positions par message : ceux du rapport d'A2. La pensée moyenne porte sur
    les décisions jouées (2 455) ; le rapport d'A2 donne 2 528, replis compris."""
    s = a4_data.arm_summary(str(ROOT / "results" / "jalon2_a2"))
    assert (s["captures"], s["episodes"], round(s["thinking"]), round(s["message_tokens"])) == (18, 30, 2455, 138)


def test_the_comparison_table_writes_numbers_the_french_way():
    a2 = {"episodes": 30, "captures": 18, "decisions": 2732, "fallbacks": 68, "retried": 410,
          "thinking": 2455.4, "message_tokens": 138.2}
    empty = {"episodes": 0, "captures": 0, "decisions": 0, "fallbacks": 0, "retried": 0,
             "thinking": 0.0, "message_tokens": 0.0}
    lines = a4_data.compare_table(a2, empty).splitlines()
    assert lines[0] == "| | A2 | Données maîtres |"
    assert "| Replis | 68 (2,5 %) | 0 (—) |" in lines
    assert "| Décisions relancées | 410 (15,0 %) | 0 (—) |" in lines
    assert "| Pensée moyenne (tokens) | 2455 | 0 |" in lines and "| Captures | 18 / 30 | 0 / 0 |" in lines


@needs_tokenizer
def test_the_cut_falls_right_after_the_message_key(a2, examples, tokenizer):
    """Le tokenizer réunit les deux-points et l'accolade : une valeur objet commence par
    « :{ », et le préfixe finit sur « message ». Quand le modèle a écrit le message comme une
    chaîne JSON (106 exemples sur 2 536 dans A2), la valeur commence par le guillemet natif,
    et le préfixe finit sur les deux-points."""
    system, tools, _ = a2
    seen = set()
    for e in examples[:300]:
        ids, cut, _ = a4_data.sender_tokens(tokenizer, system, tools, e["sender"])
        pair = tuple(tokenizer.decode([i], skip_special_tokens=False) for i in ids[cut - 1:cut + 1])
        is_text = isinstance(json.loads(e["sender"]["raw_arguments"])["message"], str)
        assert pair == ((":", '<|"|>') if is_text else ("message", ":{"))
        seen.add(is_text)
    assert seen == {True, False}


@needs_tokenizer
def test_the_sender_range_stops_at_the_end_of_the_message_value(a2, examples, tokenizer):
    """Les états gardés vont de cut - 1 au dernier token de la valeur : autant que de tokens
    de la valeur, plus un. Ce dernier token ferme la valeur : « }, » pour un objet (le
    tokenizer y réunit l'accolade et la virgule qui suit), le guillemet natif pour une
    chaîne ; la suite du tour reprend sur `reasoning`."""
    from chase.llm.gemma_format import QUOTE, format_value, render_prompt
    system, tools, _ = a2
    seen = set()
    for e in examples:
        message = json.loads(e["sender"]["raw_arguments"])["message"]
        is_text = isinstance(message, str)
        if is_text in seen or list(json.loads(e["sender"]["raw_arguments"]))[-1] != "reasoning":
            continue
        ids, cut, end = a4_data.sender_tokens(tokenizer, system, tools, e["sender"])
        if end - cut >= 127:
            continue
        # compte indépendant : les tokens dont les caractères touchent la valeur
        prompt = render_prompt(system, e["sender"]["user_prompt"], tools)
        value = format_value(message)
        a = len(prompt) + a4_data.turn(e["sender"])[1]
        encoding = tokenizer.encode(prompt + a4_data.turn(e["sender"])[0], add_special_tokens=False)
        touching = [k for k, (s, t) in enumerate(encoding.offsets) if s < a + len(value) and t > a]
        assert touching == list(range(cut, end))
        assert end - cut + 1 == len(touching) + 1 < a4_data.STATES
        last = tokenizer.decode([ids[end - 1]], skip_special_tokens=False)
        assert last == (QUOTE if is_text else "},")
        after = tokenizer.decode(ids[end:end + 4], skip_special_tokens=False)
        assert after.startswith(",reasoning" if is_text else "reasoning")
        seen.add(is_text)
    assert seen == {True, False}


@needs_tokenizer
def test_rebuilt_turns_are_the_tokens_the_bf16_stack_generated(tokenizer):
    """Sur les 198 réponses bf16 du test d'équivalence : 194 textes identiques (les 4
    autres répètent une clé de `candidates`), 190 suites de tokens identiques."""
    rows = [json.loads(l) for l in (EQUIVALENCE / "bf16.jsonl").read_text(encoding="utf-8").splitlines()]
    played = [r for r in rows if not r["fallback"]]
    same_text = sum(a4_data.turn(r)[0] == tokenizer.decode(r["completion_ids"], skip_special_tokens=False)
                    for r in played)
    same_ids = sum(tokenizer.encode(a4_data.turn(r)[0], add_special_tokens=False).ids == r["completion_ids"]
                   for r in played)
    assert (len(played), same_text, same_ids) == (198, 194, 190)


def test_cache_round_trip_and_resume(a2, examples, tiny_gemma_dir, tmp_path, monkeypatch):
    import torch
    from tokenizers import Tokenizer

    from chase.llm.latent import load_frozen, sender_states
    system, tools, _ = a2
    tok = Tokenizer.from_file(str(tiny_gemma_dir / "tokenizer.json"))
    model = load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)
    few = [e for e in examples if e["seed"] == 0][:2] + [e for e in examples if e["seed"] == 1][:1]
    assert a4_data.cache(few, system, tools, tok, model, str(tmp_path)) == 2
    assert a4_data.cache(few, system, tools, tok, model, str(tmp_path)) == 0  # reprise : rien à refaire
    assert not list(tmp_path.glob("*.tmp"))
    loaded = a4_data.load_cache(str(tmp_path))
    assert set(loaded) == {e["id"] for e in few}
    for e in few:
        ids, cut, end = a4_data.sender_tokens(tok, system, tools, e["sender"])
        ref = sender_states(model, ids, cut, min(a4_data.STATES, end - cut + 1)).to(torch.bfloat16)
        assert torch.equal(loaded[e["id"]], ref)
    # une reprise sur d'autres exemples, ou une autre règle, est refusée
    with pytest.raises(ValueError, match="seed 0"):
        a4_data.cache(few[:1] + few[2:], system, tools, tok, model, str(tmp_path))
    monkeypatch.setattr(a4_data, "STATES", 64)
    with pytest.raises(ValueError, match="seed 0"):
        a4_data.cache(few, system, tools, tok, model, str(tmp_path))
