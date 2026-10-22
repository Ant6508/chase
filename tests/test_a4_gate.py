"""Tests de la porte hors ligne d'A4 (scripts/a4_gate.py) : situations tirées de la trace
d'A2 versionnée, rejeu sur un faux client, règle et rapport. Le calcul des messages latents
et de l'entropie croisée tourne sur le gemma-4 miniature (sauté sans lui)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from chase.llm.client import LLMCallResult
from chase.llm.prompts import LATENT_SLOT, NO_MESSAGE
from chase.moves import Move
from scripts import a4_gate
from scripts.equivalence import read_trace

ROOT = Path(__file__).resolve().parents[1]
A2_TRACE = ROOT / "results" / "jalon2_a2" / "trace"


@pytest.fixture(scope="module")
def situations():
    return a4_gate.select(read_trace(str(A2_TRACE))[2])


def test_the_situations_are_the_203_of_the_a2_report(situations):
    """results/jalon2_a2.md, mesure (b) : 91,6 % (186 / 203)."""
    assert len(situations) == 203
    assert sum(s["a2_move"] in s["closer"] for s in situations) == 186


def test_in_each_situation_only_the_teammate_saw_the_target(situations):
    for s in situations:
        assert s["user_prompt"].split("\n")[1].startswith("Cible non visible")
        assert json.loads(s["message"])["cible"] is not None
        assert s["closer"] and "STAY" not in s["closer"]
        assert s["user_prompt"].endswith(s["message"])


def test_the_three_conditions_change_only_the_message_block(situations):
    s = situations[0]
    t, n, l = (a4_gate.user_prompt(s, c) for c in a4_gate.CONDITIONS)
    assert t == s["user_prompt"]
    assert n == t.replace(s["message"], NO_MESSAGE) and l == t.replace(s["message"], LATENT_SLOT)


def test_mismatched_pairs_each_example_with_another_one():
    ids = [str(k) for k in range(50)]
    other = a4_gate.mismatched(ids)
    assert set(other) == set(ids) and set(other.values()) == set(ids)
    assert all(a != b for a, b in other.items())


def test_ce_summary_weights_by_tokens_and_gives_the_recovered_share():
    records = [{"id": "a", "tokens": 100, "T": 1.0, "N": 2.0, "L32": 1.5, "M32": 2.0},
               {"id": "b", "tokens": 300, "T": 1.0, "N": 2.0, "L32": 1.0, "M32": 2.0}]
    s = a4_gate.ce_summary(records)
    assert s["ce"]["L32"] == pytest.approx(1.125)
    assert s["recovered"] == pytest.approx({"L32": 0.875, "M32": 0.0})


# --- rejeu ----------------------------------------------------------------------

class FakeClient:
    """Rapproche sous T et L, pas sous N ; une panne de la pile sur une décision donnée."""

    def __init__(self, broken=None):
        self.calls, self.broken, self.lock = [], broken, threading.Lock()

    def decide_latent(self, system, user, latent=None):
        with self.lock:
            self.calls.append((user, latent))
        if self.broken and self.broken in user and latent is None and NO_MESSAGE in user:
            return LLMCallResult(Move.STAY, "", 0, 0, 0.0, 2, True,
                                 attempt_errors=["Connection error."] * 3)
        move = Move.STAY if NO_MESSAGE in user else Move.NORTH
        return LLMCallResult(move, "r", 100, 50, 1.0, 0, False, thinking="je pense")


def _two(situations):
    out = []
    for s in situations[:2]:
        out.append({**s, "closer": ["NORTH"]})
    return out


def test_replay_interleaves_the_conditions_and_resumes(situations, tmp_path):
    few = _two(situations)
    latents = {(s["seed"], s["step"], s["pursuer"]): f"latent {k}" for k, s in enumerate(few)}
    out = str(tmp_path / "rejeu.jsonl")
    client = FakeClient()
    run = a4_gate.replay(few, latents, client, "sys", out, concurrency=1)
    assert (run["played"], run["lost"]) == (6, 0)
    assert [lat for _, lat in client.calls] == [None, None, "latent 0", None, None, "latent 1"]
    records = [json.loads(l) for l in Path(out).read_text(encoding="utf-8").splitlines()]
    assert [(r["condition"], r["closer"]) for r in records[:3]] == [("T", True), ("N", False), ("L", True)]
    again = FakeClient()
    assert a4_gate.replay(few, latents, again, "sys", out, concurrency=1)["played"] == 0
    assert again.calls == []


def test_a_decision_lost_on_a_stack_failure_is_not_written(situations, tmp_path):
    few = _two(situations)
    latents = {(s["seed"], s["step"], s["pursuer"]): "v" for s in few}
    out = str(tmp_path / "rejeu.jsonl")
    perception = few[0]["user_prompt"].split("\n")[0]
    run = a4_gate.replay(few, latents, FakeClient(broken=perception), "sys", out, concurrency=2)
    assert (run["played"], run["lost"]) == (5, 1)
    run = a4_gate.replay(few, latents, FakeClient(), "sys", out, concurrency=2)
    assert (run["played"], run["lost"]) == (1, 0)


# --- règle et rapport -----------------------------------------------------------

def _records(situations, closer: dict[str, int], fallbacks: dict[str, int] | None = None):
    """Rejeu fictif : sous chaque condition, les `closer[c]` premières situations rapprochent,
    et les `fallbacks[c]` dernières sont des replis."""
    fallbacks = fallbacks or {}
    n = len(situations)
    out = []
    for c in a4_gate.CONDITIONS:
        for k, s in enumerate(situations):
            fb = k >= n - fallbacks.get(c, 0)
            out.append({"seed": s["seed"], "step": s["step"], "pursuer": s["pursuer"], "condition": c,
                        "closer": k < closer[c] and not fb, "fallback": fb, "thinking_tokens": 2000})
    return out


def test_the_gate_passes_when_l_beats_n_stays_close_to_t_and_keeps_its_format(situations):
    b = a4_gate.behavior(situations, _records(situations, {"T": 186, "N": 130, "L": 170}))
    assert [r[3] for r in a4_gate.verdict(b)] == [True, True, True]


@pytest.mark.parametrize("closer, fallbacks, failed", [
    ({"T": 186, "N": 165, "L": 170}, {}, 0),        # 5 discordances contre 0 : p = 0,0625
    ({"T": 186, "N": 100, "L": 165}, {}, 1),        # 81,3 % contre 91,6 % : plus de 10 points
    ({"T": 186, "N": 100, "L": 180}, {"L": 11}, 2),  # 11 replis : plus de 5 % des 203 situations
    ({"T": 186, "N": 100, "L": 180}, {"T": 2, "L": 5}, 2),  # 5 replis contre 2 : plus du double
])
def test_each_criterion_can_fail_on_its_own(situations, closer, fallbacks, failed):
    b = a4_gate.behavior(situations, _records(situations, closer, fallbacks))
    assert [k for k, r in enumerate(a4_gate.verdict(b)) if not r[3]] == [failed]


def test_ten_points_exactly_is_accepted(situations):
    # T 186 / 203 = 91,6 % ; L doit rapprocher au moins 91,6 % - 10 points = 81,6 %, soit 166
    b = a4_gate.behavior(situations, _records(situations, {"T": 186, "N": 100, "L": 166}))
    assert a4_gate.verdict(b)[1][3]
    b = a4_gate.behavior(situations, _records(situations, {"T": 186, "N": 100, "L": 165}))
    assert not a4_gate.verdict(b)[1][3]


def test_an_incomplete_replay_is_refused(situations):
    with pytest.raises(SystemExit, match="ne couvre pas"):
        a4_gate.behavior(situations, _records(situations, {"T": 1, "N": 1, "L": 1})[:-1])


def test_the_report_states_the_verdict_and_the_offline_curve(situations):
    records = _records(situations, {"T": 186, "N": 130, "L": 170})
    ce = a4_gate.ce_summary([{"id": "a", "tokens": 10, "T": 1.0, "N": 2.0, "L32": 1.2, "M32": 2.0}])
    text = a4_gate.report(situations, records, ce, {"inner": {"val_cos_distance": 0.2},
                          "outer": {"best": {"val_ce": 1.2, "examples": 3000}}}, "abcd")
    assert "**Verdict : la porte est franchie.**" in text
    assert "| L32 | 1,2000 | 80,0 % |" in text and "Liens `abcd`" in text
    assert "distance cosinus de validation (1 − cos) 0,2000" in text
    failed = a4_gate.report(situations, _records(situations, {"T": 186, "N": 130, "L": 131}), None, {}, "x")
    assert "n’est pas franchie" in failed and "lien dédié" in failed


# --- calcul sur le modèle miniature ----------------------------------------------

def test_ce_record_measures_every_condition_on_the_tiny_model(tiny_gemma_dir, tmp_path):
    import torch
    from tokenizers import Tokenizer

    from chase.llm import links as lk
    from chase.llm.latent import load_frozen
    from scripts.a4_data import pairs

    system, tools, records = read_trace(str(A2_TRACE))
    e = sorted((e for e in pairs(records) if e["seed"] == 0),
               key=lambda e: len(e["receiver_turn"]["thinking"]))[0]
    model = load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)
    tok = Tokenizer.from_file(str(tiny_gemma_dir / "tokenizer.json"))
    torch.manual_seed(0)
    lk.save_inner(lk.Adapter(64), str(tmp_path))
    lk.save_outer(lk.CrossModelAdapter(64, 64), str(tmp_path))
    messenger = a4_gate.Messenger(model, tok, str(tmp_path), system, tools)
    v = messenger.from_turn(e["sender"], 32)
    assert v.shape == (32, 64)
    states = {e["id"]: torch.randn(128, 64), "autre": torch.randn(128, 64)}
    encode = lambda t: tok.encode(t, add_special_tokens=False).ids  # noqa: E731
    r = a4_gate.ce_record(model, encode, tok.token_to_id("<pad>"), system, tools, e, messenger,
                          states, "autre")
    assert set(r) == {"id", "tokens", "T", "N", "L8", "L16", "L32", "L64", "L128", "M32"}
    assert all(r[k] > 0 for k in r if k not in ("id", "tokens"))
