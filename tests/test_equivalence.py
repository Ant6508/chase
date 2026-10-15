"""Tests du test d'équivalence de pile (scripts/equivalence.py) : faux client, tokenizer
de test (un token par caractère, tests/conftest.py), sans réseau."""

from __future__ import annotations

import json

import pytest

import scripts.equivalence as eq
from chase.llm.client import LLMCallResult
from chase.llm.gemma_format import render_prompt
from chase.moves import Move


def _record(seed=0, step=0, pursuer=0, visible=False, fallback=False, move="NORTH", **kw):
    second = "Cible non visible." if not visible else "Cible visible en C1a.2, à 2 pas par les couloirs."
    return {"seed": seed, "step": step, "pursuer": pursuer, "fallback": fallback, "move": move,
            "perception": f"Tu es en K1.\n{second}\nDirections :", "user_prompt": f"prompt {seed}-{step}",
            "thinking_tokens": 100, "prompt_tokens": kw.get("prompt_tokens", 10)}


# --- sélection ------------------------------------------------------------------

def test_stratum_reads_the_visibility_line():
    assert eq.stratum(_record(visible=True)) == eq.VISIBLE
    assert eq.stratum(_record(visible=False)) == eq.HIDDEN


def test_select_draws_each_stratum_without_fallbacks_in_seed_order():
    records = ([_record(seed=s, visible=True) for s in range(10)]
               + [_record(seed=s, step=1) for s in range(10)]
               + [_record(seed=s, step=2, fallback=True) for s in range(10)])
    chosen = eq.select(records, {eq.VISIBLE: 3, eq.HIDDEN: 4}, seed=0)
    assert sum(c["stratum"] == eq.VISIBLE for c in chosen) == 3
    assert sum(c["stratum"] == eq.HIDDEN for c in chosen) == 4
    assert all(c["step"] != 2 for c in chosen)
    assert chosen == sorted(chosen, key=eq.key)
    assert chosen == eq.select(records, {eq.VISIBLE: 3, eq.HIDDEN: 4}, seed=0)
    assert set(chosen[0]) == {"seed", "step", "pursuer", "stratum", "user_prompt", "trace_move",
                              "trace_thinking_tokens"}


def test_select_on_the_a2_campaign_gives_60_visible_and_140_hidden():
    _, _, records = eq.read_trace(eq.A2_TRACE)
    chosen = eq.select(records)
    assert len(chosen) == 200
    assert sum(c["stratum"] == eq.VISIBLE for c in chosen) == 60


def test_select_command_refuses_a_changed_system_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(eq, "system_prompt", lambda arm: "autre prompt")
    with pytest.raises(SystemExit, match="a changé"):
        eq.main(["select", "--out", str(tmp_path / "s.jsonl")])


def test_check_template_compares_rendered_prompts_with_the_trace(tmp_path):
    tools = [{"type": "function", "function": {"name": "move", "description": "d",
                                               "parameters": {"type": "object", "properties": {}}}}]
    (tmp_path / "system_prompt.txt").write_text("sys", encoding="utf-8")
    (tmp_path / "tools.json").write_text(json.dumps(tools), encoding="utf-8")
    exact = len(render_prompt("sys", "prompt 0-0", tools))  # tokenizer de test : 1 par caractère
    lines = [_record(prompt_tokens=exact), _record(step=1, prompt_tokens=exact),
             _record(step=2, fallback=True, prompt_tokens=0)]
    lines[1]["user_prompt"] = "prompt 0-0 plus long"
    (tmp_path / "seed_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    compared, gaps = eq.check_template(str(tmp_path))
    assert compared == 2
    assert gaps == [(0, 1, 0, exact + len(" plus long"), exact)]


# --- rejeu ----------------------------------------------------------------------

class _Client:
    def __init__(self):
        self.calls = []

    def decide(self, system_prompt, user_prompt, message_spec=None):
        self.calls.append((system_prompt, user_prompt, message_spec))
        return LLMCallResult(move=Move.EAST, reasoning="r", prompt_tokens=50, completion_tokens=7,
                             latency_ms=2000.0, retries=1, fallback=False, thinking="abcd",
                             finish_reason="tool_calls", attempt_errors=["coupé"])


def test_replay_plays_each_situation_with_the_a2_prompt_and_resumes(tmp_path):
    from chase.llm.message import A2_SPEC
    from chase.llm.prompts import system_prompt
    situations = eq.select([_record(seed=s, visible=s < 2) for s in range(5)],
                           {eq.VISIBLE: 2, eq.HIDDEN: 3})
    out = tmp_path / "q6k.jsonl"
    client = _Client()
    meta = eq.replay(situations[:3], client, str(out), concurrency=2)
    assert meta["played"] == 3 and meta["completion_tokens"] == 21
    assert {c[0] for c in client.calls} == {system_prompt("A2")}
    assert {c[2] for c in client.calls} == {A2_SPEC}
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert (first["move"], first["trace_move"], first["thinking_tokens"]) == ("EAST", "NORTH", 4)

    meta = eq.replay(situations, client, str(out), concurrency=2)
    assert meta["played"] == 2
    assert len(out.read_text(encoding="utf-8").splitlines()) == 5


def test_replay_command_writes_the_meta_file(tmp_path, monkeypatch):
    situations = tmp_path / "s.jsonl"
    rows = eq.select([_record(seed=s, visible=s < 1) for s in range(3)], {eq.VISIBLE: 1, eq.HIDDEN: 2})
    situations.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(eq, "make_client", lambda *a: _Client())
    out = tmp_path / "bf16.jsonl"
    assert eq.main(["replay", "--situations", str(situations), "--out", str(out),
                    "--backend", "transformers", "--limit", "2"]) == 0
    meta = json.loads((tmp_path / "bf16.jsonl.meta.json").read_text(encoding="utf-8"))
    assert (meta["played"], meta["backend"], meta["concurrency"]) == (2, "transformers", 8)


# --- verdict --------------------------------------------------------------------

def _played(n_agree: int, n: int = 10, thinking: int = 100, fallbacks: int = 0) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append({"seed": i, "step": 0, "pursuer": 0, "stratum": eq.HIDDEN if i % 2 else eq.VISIBLE,
                     "trace_move": "NORTH", "move": "NORTH" if i < n_agree else "SOUTH",
                     "fallback": i >= n - fallbacks, "retries": 0, "thinking_tokens": thinking,
                     "latency_ms": 1000.0, "attempt_errors": []})
    return rows


def test_verdict_passes_when_the_three_criteria_hold():
    rows = eq.verdict(eq.summarize(_played(9)), eq.summarize(_played(9, thinking=110)))
    assert [r[3] for r in rows] == [True, True, True]


@pytest.mark.parametrize("bf16, failed", [
    (dict(n_agree=8), 0),            # 80 % contre 90 % : plus de 5 points d'écart
    (dict(n_agree=9, thinking=120), 1),
    (dict(n_agree=9, fallbacks=2), 2),
])
def test_verdict_fails_on_each_criterion(bf16, failed):
    rows = eq.verdict(eq.summarize(_played(9)), eq.summarize(_played(**bf16)))
    assert [not r[3] for r in rows] == [i == failed for i in range(3)]


def test_one_isolated_fallback_is_tolerated_when_q6k_has_none():
    rows = eq.verdict(eq.summarize(_played(9)), eq.summarize(_played(9, fallbacks=1)))
    assert rows[2][3]


def test_calls_read_counts_failed_attempts_per_attempt():
    rows = _played(10)
    rows[0].update(retries=2, attempt_errors=[f"{eq.NO_CALL} (finish_reason=length)"] * 2)
    assert eq.summarize(rows)["calls_read"] == pytest.approx(1 - 2 / 12)


def test_report_gives_the_verdict_and_the_table():
    situations = [{"seed": i} for i in range(10)]
    meta = {"concurrency": 8, "tokens_per_s": 120.0, "peak_gpu_gb": None, "played": 10}
    text = eq.report(situations, _played(9), _played(9), meta, dict(meta, peak_gpu_gb=33.5))
    assert "**Verdict : la pile bf16 est équivalente à la pile Q6_K.**" in text
    assert "| Accord avec le coup de la trace | 90.0% (9 / 10) | 90.0% (9 / 10) |" in text
    assert "33.5 Go" in text
    assert "Accord direct entre les deux rejeux : 100.0% (10 / 10)." in text
