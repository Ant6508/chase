"""Tests du test d'équivalence de pile (scripts/equivalence.py) : faux client, tokenizer
de test (un token par caractère, tests/conftest.py), sans réseau."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.equivalence as eq
from chase.llm.client import LLMCallResult
from chase.llm.gemma_format import render_prompt
from chase.moves import Move

ROOT = Path(__file__).resolve().parents[1]


def _record(seed=0, step=0, pursuer=0, visible=False, fallback=False, move="NORTH", **kw):
    second = "Cible non visible." if not visible else "Cible visible en C1a.2, à 2 pas par les couloirs."
    return {"seed": seed, "step": step, "pursuer": pursuer, "fallback": fallback, "move": move,
            "perception": f"Tu es en K1.\n{second}\nDirections :", "user_prompt": f"prompt {seed}-{step}",
            "thinking_tokens": 100, "prompt_tokens": kw.get("prompt_tokens", 10)}


def _situations(n: int) -> list[dict]:
    return eq.select([_record(seed=s, visible=s < 1) for s in range(n)], {eq.VISIBLE: 1, eq.HIDDEN: n - 1})


def _write(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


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


def test_select_on_the_a2_campaign_gives_back_the_committed_situations():
    _, _, records = eq.read_trace(eq.A2_TRACE)
    chosen = eq.select(records)
    assert len(chosen) == 200
    assert sum(c["stratum"] == eq.VISIBLE for c in chosen) == 60
    assert chosen == eq._jsonl(str(ROOT / "results" / "jalon3_a4_equivalence" / "situations.jsonl"))


def test_select_command_refuses_a_changed_system_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(eq, "system_prompt", lambda arm: "autre prompt")
    with pytest.raises(SystemExit, match="a changé"):
        eq.main(["select", "--out", str(tmp_path / "s.jsonl")])


def test_sample_is_random_but_reproducible_and_in_seed_order():
    situations = _situations(30)
    picked = eq.sample(situations, 5)
    assert picked == eq.sample(situations, 5)
    assert picked == sorted(picked, key=eq.key)
    assert picked != situations[:5]


def test_check_template_compares_rendered_prompts_with_the_trace(tmp_path):
    tools = [{"type": "function", "function": {"name": "move", "description": "d",
                                               "parameters": {"type": "object", "properties": {}}}}]
    (tmp_path / "system_prompt.txt").write_text("sys", encoding="utf-8")
    (tmp_path / "tools.json").write_text(json.dumps(tools), encoding="utf-8")
    exact = len(render_prompt("sys", "prompt 0-0", tools))  # tokenizer de test : 1 par caractère
    lines = [_record(prompt_tokens=exact), _record(step=1, prompt_tokens=exact),
             _record(step=2, fallback=True, prompt_tokens=0)]
    lines[1]["user_prompt"] = "prompt 0-0 plus long"
    _write(tmp_path / "seed_0.jsonl", lines)
    compared, gaps = eq.check_template(str(tmp_path))
    assert compared == 2
    assert gaps == [(0, 1, 0, exact + len(" plus long"), exact)]


# --- rejeu ----------------------------------------------------------------------

class _Client:
    def __init__(self, fallback_errors=None):
        self.calls = []
        self.fallback_errors = fallback_errors

    def decide(self, system_prompt, user_prompt, message_spec=None):
        self.calls.append((system_prompt, user_prompt, message_spec))
        if self.fallback_errors is not None:
            return LLMCallResult(move=Move.STAY, reasoning="repli", prompt_tokens=0,
                                 completion_tokens=0, latency_ms=0.0, retries=2, fallback=True,
                                 attempt_errors=list(self.fallback_errors))
        return LLMCallResult(move=Move.EAST, reasoning="r", prompt_tokens=50, completion_tokens=7,
                             latency_ms=2000.0, retries=1, fallback=False, thinking="abcd",
                             raw_arguments='{"direction":"EAST"}', finish_reason="tool_calls",
                             attempt_errors=["coupé"], completion_ids=[1, 2])


def test_replay_plays_each_situation_with_the_a2_prompt_and_resumes(tmp_path):
    from chase.llm.message import A2_SPEC
    from chase.llm.prompts import system_prompt
    situations = _situations(5)
    out = tmp_path / "q6k.jsonl"
    client = _Client()
    run = eq.replay(situations[:3], client, str(out), concurrency=2)
    assert (run["played"], run["lost"], run["completion_tokens"]) == (3, 0, 21)
    assert {c[0] for c in client.calls} == {system_prompt("A2")}
    assert {c[2] for c in client.calls} == {A2_SPEC}
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert (first["move"], first["trace_move"], first["thinking_tokens"]) == ("EAST", "NORTH", 4)
    # la réponse est gardée, pour analyser un écart sans relouer le pod
    assert (first["thinking"], first["raw_arguments"], first["completion_ids"]) == (
        "abcd", '{"direction":"EAST"}', [1, 2])

    run = eq.replay(situations, client, str(out), concurrency=2)
    assert run["played"] == 2
    assert len(out.read_text(encoding="utf-8").splitlines()) == 5


@pytest.mark.parametrize("errors", [
    ["réponse sans appel d'outil valide (finish_reason=length)"] * 3,
    ["message invalide : champ(s) manquant(s) : moi"] * 3,
    ["Error code: 400 - {'error': 'Engine protocol predict stream returned an error: "
     "{\"code\":500,\"message\":\"The model produced output that does not match the expected "
     "peg-gemma4 format\",\"type\":\"server_error\"}'}"] * 3,
])
def test_a_fallback_of_the_model_is_recorded(tmp_path, errors):
    run = eq.replay(_situations(2), _Client(errors), str(tmp_path / "o.jsonl"), concurrency=1)
    assert (run["played"], run["lost"]) == (2, 0)


@pytest.mark.parametrize("errors", [
    ["Connection error."] * 3,
    ["Request timed out."] * 3,
    ["génération en échec : RuntimeError('CUDA error')"] * 3,
    ["réponse sans appel d'outil valide (finish_reason=length)", "Connection error.",
     "réponse sans appel d'outil valide (finish_reason=length)"],
])
def test_a_fallback_caused_by_the_stack_is_not_recorded_and_will_be_replayed(tmp_path, errors):
    out = tmp_path / "o.jsonl"
    run = eq.replay(_situations(2), _Client(errors), str(out), concurrency=1)
    assert (run["played"], run["lost"]) == (0, 2)
    assert not out.exists() or out.read_text(encoding="utf-8") == ""


def test_replay_command_fails_on_lost_decisions_and_the_rerun_replays_them(tmp_path, monkeypatch):
    situations = tmp_path / "s.jsonl"
    _write(situations, _situations(3))
    out = tmp_path / "bf16.jsonl"
    args = ["replay", "--situations", str(situations), "--out", str(out), "--backend", "transformers"]
    monkeypatch.setattr(eq, "make_client", lambda *a: _Client(["Connection error."] * 3))
    assert eq.main(args) == 1
    monkeypatch.setattr(eq, "make_client", lambda *a: _Client())
    assert eq.main(args) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def test_meta_adds_up_the_passes_and_an_empty_pass_leaves_it_alone(tmp_path, monkeypatch):
    situations = tmp_path / "s.jsonl"
    _write(situations, _situations(3))
    out = tmp_path / "bf16.jsonl"
    meta_path = tmp_path / "bf16.jsonl.meta.json"
    monkeypatch.setattr(eq, "make_client", lambda *a: _Client())
    base = ["replay", "--situations", str(situations), "--out", str(out), "--backend", "transformers"]
    assert eq.main(base + ["--limit", "2"]) == 0
    assert eq.main(base) == 0
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (meta["played"], len(meta["passes"]), meta["completion_tokens"]) == (3, 2, 21)
    assert (meta["backend"], meta["concurrency"]) == ("transformers", 8)
    assert eq.main(base) == 0  # rien à rejouer
    assert json.loads(meta_path.read_text(encoding="utf-8")) == meta


def test_resuming_with_other_options_is_refused_before_loading_the_model(tmp_path, monkeypatch):
    situations = tmp_path / "s.jsonl"
    _write(situations, _situations(2))
    out = tmp_path / "bf16.jsonl"
    monkeypatch.setattr(eq, "make_client", lambda *a: _Client())
    base = ["replay", "--situations", str(situations), "--out", str(out), "--backend", "transformers"]
    assert eq.main(base + ["--limit", "1"]) == 0
    monkeypatch.setattr(eq, "make_client", lambda *a: pytest.fail("modèle chargé"))
    with pytest.raises(SystemExit, match="mêmes options"):
        eq.main(base + ["--concurrency", "16"])


def test_a_truncated_last_line_is_dropped_and_replayed(tmp_path):
    situations = _situations(3)
    out = tmp_path / "o.jsonl"
    eq.replay(situations[:1], _Client(), str(out), concurrency=1)
    with out.open("a", encoding="utf-8") as f:
        f.write('{"seed": 1, "step"')  # processus tué pendant l'écriture
    run = eq.replay(situations, _Client(), str(out), concurrency=1)
    assert run["played"] == 2
    assert len(eq._jsonl(str(out))) == 3


def test_an_unreadable_line_in_the_middle_is_an_error(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text('{"seed": 0, "step"\n{"seed": 1, "step": 0, "pursuer": 0}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        eq.replay(_situations(2), _Client(), str(out), concurrency=1)


# --- verdict --------------------------------------------------------------------

def _played(n_agree: int, n: int = 10, thinking: int = 100, fallbacks: int = 0) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append({"seed": i, "step": 0, "pursuer": 0, "stratum": eq.HIDDEN if i % 2 else eq.VISIBLE,
                     "trace_move": "NORTH", "move": "NORTH" if i < n_agree else "SOUTH",
                     "fallback": i >= n - fallbacks, "retries": 0, "thinking_tokens": thinking,
                     "latency_ms": 1000.0, "attempt_errors": []})
    return rows


def _verdict(q6k, bf16):
    return [r[3] for r in eq.compare(q6k, bf16)[2]]


def test_verdict_passes_when_the_three_criteria_hold():
    assert _verdict(_played(9), _played(9, thinking=110)) == [True, True, True]


@pytest.mark.parametrize("bf16, failed", [
    (dict(n_agree=8), 0),            # 80 % contre 90 % : plus de 5 points d'écart
    (dict(n_agree=9, thinking=120), 1),
    (dict(n_agree=9, fallbacks=2), 2),
])
def test_verdict_fails_on_each_criterion(bf16, failed):
    assert [not ok for ok in _verdict(_played(9), _played(**bf16))] == [i == failed for i in range(3)]


def test_exactly_five_points_below_is_accepted():
    """105/200 contre 95/200 : en flottants, 0,475 < 0,525 − 0,05 refuserait l'écart."""
    assert _verdict(_played(105, n=200), _played(95, n=200))[0]


def test_one_isolated_fallback_is_tolerated_when_q6k_has_none():
    assert _verdict(_played(9), _played(9, fallbacks=1))[2]


def test_fallbacks_are_capped_at_twice_those_of_q6k():
    q6k = _played(8, fallbacks=2)
    assert _verdict(q6k, _played(6, fallbacks=4))[2]
    assert not _verdict(q6k, _played(5, fallbacks=5))[2]


def test_a_fallback_counts_as_a_disagreement():
    """Un repli joue STAY ; aucune décision tirée de la trace n'a STAY pour coup."""
    rows = _played(10, fallbacks=1)
    rows[-1]["move"] = "STAY"
    assert eq.compare(rows, _played(10))[0]["agree"] == 9


def test_thinking_is_compared_on_the_situations_without_fallback_on_either_side():
    """Une situation difficile, longue à penser, où seule la pile bf16 se replie, sortirait de
    la seule moyenne bf16 et masquerait une pensée plus longue."""
    q6k, bf16 = _played(10), _played(10, fallbacks=1)
    q6k[-1]["thinking_tokens"] = 5000
    sq, sb, rows, common = eq.compare(q6k, bf16)
    assert (sq["thinking"], sb["thinking"], len(common)) == (100, 100, 9)
    assert rows[1][3]


def test_calls_read_counts_unreadable_calls_of_both_stacks_per_attempt():
    rows = _played(10)
    rows[0].update(retries=2, attempt_errors=[f"{eq.NO_CALL} (finish_reason=length)",
                                              f"Error code: 400 - {eq.PEG}"])
    assert eq.summarize(rows)["calls_read"] == pytest.approx(1 - 2 / 12)


# --- rapport --------------------------------------------------------------------

def _report_inputs():
    situations = [{"seed": i, "step": 0, "pursuer": 0, "trace_thinking_tokens": 120} for i in range(10)]
    meta = {"concurrency": 8, "tokens_per_s": 120.0, "peak_gpu_gb": None, "played": 10,
            "template": "abc"}
    return situations, meta


def test_report_gives_the_verdict_and_the_table():
    situations, meta = _report_inputs()
    text = eq.report(situations, _played(9), _played(9), meta,
                     dict(meta, peak_gpu_gb=33.5, reserved_gpu_gb=36.25),
                     dict(meta, concurrency=16, played=48, peak_gpu_gb=40.0, reserved_gpu_gb=44.0))
    assert "**Verdict : la pile bf16 est équivalente à la pile Q6_K.**" in text
    assert "| Accord avec le coup de la trace | 90,0 % (9 / 10) | 90,0 % (9 / 10) |" in text
    assert "| … même mesure dans la trace d'A2 | 120 | |" in text
    assert "33,5 Go / 36,2 Go" in text
    assert "Accord direct entre les deux rejeux, hors replis : 100,0 % (10 / 10)." in text
    assert "Sonde par lots de 16 : 48 situations" in text
    assert "Gabarit `abc`." in text


def test_report_says_when_the_stack_is_not_equivalent():
    situations, meta = _report_inputs()
    text = eq.report(situations, _played(9), _played(5), meta, meta)
    assert "n’est pas équivalente" in text and "campagne témoin" in text


@pytest.mark.parametrize("bf16", [_played(9)[:9], _played(9) + _played(9)[:1]])
def test_report_refuses_a_replay_that_does_not_cover_each_situation_once(bf16):
    situations, meta = _report_inputs()
    with pytest.raises(SystemExit, match="ne couvre pas"):
        eq.report(situations, _played(9), bf16, meta, meta)
