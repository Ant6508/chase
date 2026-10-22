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


@pytest.mark.parametrize("ids", [[], ["seul"]])
def test_mismatched_needs_at_least_two_examples(ids):
    # un seul exemple serait apparié à lui-même : M ne serait plus un témoin
    with pytest.raises(ValueError):
        a4_gate.mismatched(ids)


def test_ce_summary_weights_by_tokens_and_gives_the_recovered_share():
    records = [{"id": "a", "tokens": 100, "n_states": 40, "T": 1.0, "N": 2.0, "L32": 1.5,
                "D32": 1.5, "M32": 2.0},
               {"id": "b", "tokens": 300, "n_states": 128, "T": 1.0, "N": 2.0, "L32": 1.0,
                "D32": 2.0, "M32": 2.0}]
    s = a4_gate.ce_summary(records)
    assert s["ce"]["L32"] == pytest.approx(1.125)
    assert "n_states" not in s["ce"]
    assert s["recovered"] == pytest.approx({"L32": 0.875, "D32": 0.125, "M32": 0.0})
    assert "negative_gap" not in s
    # pour chaque m, les exemples dont les états lus comptent moins de m vecteurs
    assert s["short"] == {8: 0, 16: 0, 32: 0, 64: 1, 128: 1}


def test_ce_summary_flags_a_message_that_does_not_help():
    s = a4_gate.ce_summary([{"id": "a", "tokens": 10, "T": 2.0, "N": 1.5, "L32": 1.8}])
    assert s["negative_gap"] is True


def test_ce_summary_refuses_an_empty_measure():
    with pytest.raises(ValueError):
        a4_gate.ce_summary([])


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


class ModelFallbackClient(FakeClient):
    """Le modèle oublie l'argument `message` trois fois de suite sous L : un repli du modèle,
    pas une panne de la pile."""

    def decide_latent(self, system, user, latent=None):
        if latent is None:
            return super().decide_latent(system, user, latent)
        return LLMCallResult(Move.STAY, "", 0, 0, 0.0, 2, True, thinking="",
                             attempt_errors=["message invalide : pas d'argument `message`"] * 3)


def test_a_model_fallback_is_written_and_counted_as_a_fallback(situations, tmp_path):
    few = _two(situations)
    latents = {(s["seed"], s["step"], s["pursuer"]): "v" for s in few}
    out = str(tmp_path / "rejeu.jsonl")
    run = a4_gate.replay(few, latents, ModelFallbackClient(), "sys", out, concurrency=2)
    assert (run["played"], run["lost"]) == (6, 0)
    records = [json.loads(l) for l in Path(out).read_text(encoding="utf-8").splitlines()]
    assert sorted(r["condition"] for r in records if r["fallback"]) == ["L", "L"]
    assert a4_gate.behavior(few, records)["fallbacks"] == {"T": 0, "N": 0, "L": 2}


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
    ({"T": 186, "N": 165, "L": 170}, {}, [0]),        # 5 discordances contre 0 : p = 0,0625
    ({"T": 186, "N": 100, "L": 165}, {}, [1]),        # 81,3 % contre 91,6 % : plus de 10 points
    ({"T": 186, "N": 100, "L": 180}, {"L": 11}, [2]),  # 11 replis : plus de 5 % des 203 situations
    ({"T": 186, "N": 100, "L": 180}, {"T": 2, "L": 5}, [2]),  # 5 replis contre 2 : plus du double
    ({"T": 186, "N": 100, "L": 180}, {"L": 1}, []),    # un repli isolé, T sans repli : toléré
    ({"T": 186, "N": 100, "L": 180}, {"L": 2}, [2]),   # deux replis, T sans repli : refusé
])
def test_each_criterion_can_fail_on_its_own(situations, closer, fallbacks, failed):
    b = a4_gate.behavior(situations, _records(situations, closer, fallbacks))
    assert [k for k, r in enumerate(a4_gate.verdict(b)) if not r[3]] == failed


def test_the_ten_point_threshold_is_exact_in_integers(situations):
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
    ce = a4_gate.ce_summary([{"id": "a", "tokens": 10, "n_states": 20, "T": 1.0, "N": 2.0,
                              "L32": 1.2, "D32": 1.1, "M32": 2.0}])
    ce["val_seeds"] = [224, 225, 226, 227, 228, 229]
    text = a4_gate.report(situations, records, ce, {"inner": {"val_cos_distance": 0.2},
                          "outer": {"best": {"val_ce": 1.2, "examples": 3000}}}, "abcd")
    assert "**Verdict : la porte est franchie.**" in text
    assert "Liens `abcd`" in text and "seeds 224 à 229" in text
    assert "| T | 1,0000 | — |" in text and "| M32 | 2,0000 | 0,0 % |" in text
    # L(m) et D(m) côte à côte, et le nombre d'exemples où L(m) a moins de m vecteurs
    assert "| 32 | 1,2000 | 80,0 % | 1,1000 | 90,0 % | 1 |" in text
    assert "replis compris" in text
    assert "distance cosinus de validation (1 − cos) 0,2000" in text
    assert "plus basse que sous T" not in text
    failed = a4_gate.report(situations, _records(situations, {"T": 186, "N": 130, "L": 131}), None, {}, "x")
    assert "n’est pas franchie" in failed and "lien dédié" in failed


def test_the_report_flags_a_negative_gap(situations):
    ce = a4_gate.ce_summary([{"id": "a", "tokens": 10, "T": 2.0, "N": 1.5, "L32": 1.8}])
    text = a4_gate.report(situations, _records(situations, {"T": 186, "N": 130, "L": 170}), ce, {}, "x")
    assert "plus basse que sous T" in text


# --- lignes de commande du rejeu et du rapport, sans modèle ----------------------

class _MainClient(FakeClient):
    """Le client de `transformers_client`, sans modèle ; `fail` simule un processus tué."""

    class engine:  # noqa: N801
        model = tokenizer = None

    def __init__(self, fail=False):
        super().__init__()
        self.fail = fail

    def decide_latent(self, system, user, latent=None):
        if self.fail:
            raise RuntimeError("processus tué")
        return super().decide_latent(system, user, latent)


class _Messenger:
    def __init__(self, *args):
        pass

    def from_turn(self, sender, m):
        return "v"


def _links(path: Path, outer: bytes = b"externe") -> str:
    (path / "inner").mkdir(parents=True, exist_ok=True)
    (path / "inner" / "adapter.pt").write_bytes(b"interne")
    (path / "outer.pt").write_bytes(outer)
    return str(path)


@pytest.fixture
def replay_cli(situations, tmp_path, monkeypatch):
    """`main(["replay", …])` sur un faux client : rend une fonction qui lance la commande."""
    pytest.importorskip("torch")  # chase.llm.links, pour l'empreinte
    import scripts.run_llm as run_llm
    state = {"fail": False}
    monkeypatch.setattr(run_llm, "transformers_client",
                        lambda cfg, model_dir, batch: _MainClient(fail=state["fail"]))
    monkeypatch.setattr(a4_gate, "Messenger", _Messenger)
    sit = tmp_path / "situations.jsonl"
    sit.write_text("".join(json.dumps(s) + "\n" for s in _two(situations)), encoding="utf-8")
    links, out = _links(tmp_path / "links"), str(tmp_path / "porte.jsonl")

    def run(concurrency=2, links=links):
        return a4_gate.main(["replay", "--situations", str(sit), "--links", links, "--out", out,
                             "--hf-model", "hf", "--concurrency", str(concurrency)])
    run.out = out
    run.kill = lambda: state.update(fail=True)
    return run


def _meta(path: str) -> dict:
    return json.loads(Path(path + ".meta.json").read_text(encoding="utf-8"))


def test_a_killed_first_replay_leaves_its_meta(replay_cli):
    replay_cli.kill()
    with pytest.raises(RuntimeError, match="tué"):
        replay_cli()
    meta = _meta(replay_cli.out)
    assert meta["concurrency"] == 2 and meta["hf_model"] == "hf" and meta["passes"] == []
    assert len(meta["links"]) == 16


def test_the_replay_command_notes_its_passes_and_refuses_other_links_or_concurrency(replay_cli, tmp_path):
    assert replay_cli() == 0
    assert len(Path(replay_cli.out).read_text(encoding="utf-8").splitlines()) == 6
    assert [p["played"] for p in _meta(replay_cli.out)["passes"]] == [6]
    assert replay_cli() == 0  # rien à rejouer : pas de passage de plus
    assert [p["played"] for p in _meta(replay_cli.out)["passes"]] == [6]
    with pytest.raises(SystemExit, match="concurrence"):
        replay_cli(concurrency=4)
    other = _links(tmp_path / "autres", outer=b"autre externe")
    with pytest.raises(SystemExit, match="liens"):
        replay_cli(links=other)


def _report_cli(tmp_path, situations, replay_links: str, ce_links: str | None = None):
    pytest.importorskip("torch")
    links = _links(tmp_path / "links")
    sit, rep = tmp_path / "situations.jsonl", tmp_path / "porte.jsonl"
    sit.write_text("".join(json.dumps(s) + "\n" for s in situations), encoding="utf-8")
    records = _records(situations, {"T": 186, "N": 130, "L": 170})
    rep.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    Path(str(rep) + ".meta.json").write_text(json.dumps({"links": replay_links}), encoding="utf-8")
    argv = ["report", "--situations", str(sit), "--replay", str(rep), "--links", links,
            "--out", str(tmp_path / "porte.md")]
    if ce_links is not None:
        ce = tmp_path / "ce.jsonl"
        ce.write_text(json.dumps({"id": "a", "tokens": 10, "T": 1.0, "N": 2.0, "L32": 1.2}) + "\n",
                      encoding="utf-8")
        Path(str(ce) + ".meta.json").write_text(json.dumps(
            {"links": ce_links, "limit": None, "val_seeds": [224, 225, 226, 227, 228, 229]}),
            encoding="utf-8")
        argv += ["--ce", str(ce)]
    return argv, links


def test_the_report_refuses_a_replay_made_with_other_links(situations, tmp_path):
    argv, links = _report_cli(tmp_path, situations, "0000000000000000")
    from chase.llm import links as lk
    with pytest.raises(SystemExit, match="liens"):
        a4_gate.main(argv)
    argv, _ = _report_cli(tmp_path, situations, lk.fingerprint(links), ce_links="0000000000000000")
    with pytest.raises(SystemExit, match="liens"):
        a4_gate.main(argv)
    argv, _ = _report_cli(tmp_path, situations, lk.fingerprint(links), ce_links=lk.fingerprint(links))
    assert a4_gate.main(argv) == 0
    assert "seeds 224 à 229" in (tmp_path / "porte.md").read_text(encoding="utf-8")


# --- calcul sur le modèle miniature ----------------------------------------------

def test_ce_record_measures_every_condition_on_the_tiny_model(tiny_gemma_dir, tmp_path):
    import torch
    from tokenizers import Tokenizer

    from chase.llm import links as lk
    from chase.llm.latent import latent_rollout, load_frozen, sender_states
    from scripts.a4_data import pairs, sender_tokens

    system, tools, records = read_trace(str(A2_TRACE))
    e = sorted((e for e in pairs(records) if e["seed"] == 0),
               key=lambda e: len(e["receiver_turn"]["thinking"]))[0]
    model = load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)
    tok = Tokenizer.from_file(str(tiny_gemma_dir / "tokenizer.json"))
    torch.manual_seed(0)
    lk.save_inner(lk.Adapter(64), str(tmp_path))
    lk.save_outer(lk.CrossModelAdapter(64, 64), str(tmp_path))
    messenger = a4_gate.Messenger(model, tok, str(tmp_path), system, tools)
    # le message de la porte vient du déroulé latent, pas des états lus en teacher forcing
    v = messenger.from_turn(e["sender"], 32)
    ids, cut, _ = sender_tokens(tok, system, tools, e["sender"])
    rolled = latent_rollout(model, messenger.inner, ids, cut, 32)
    assert v.shape == (32, 64)
    assert torch.equal(v, lk.message(messenger.inner, messenger.outer, rolled, 32, model.dtype))
    assert not torch.allclose(v, messenger.from_states(sender_states(model, ids, cut, 32), 32))

    rollouts = []
    real = messenger.rollout
    messenger.rollout = lambda sender, m: rollouts.append(m) or real(sender, m)
    # des états lus plus courts que les grandes longueurs : L64 et L128 n'en ont que 40
    states = {e["id"]: torch.randn(40, 64), "autre": torch.randn(128, 64)}
    encode = lambda t: tok.encode(t, add_special_tokens=False).ids  # noqa: E731
    r = a4_gate.ce_record(model, encode, tok.token_to_id("<pad>"), system, tools, e, messenger,
                          states, "autre")
    assert set(r) == {"id", "tokens", "n_states", "T", "N", "M32",
                      *(f"{c}{m}" for c in "LD" for m in a4_gate.LENGTHS)}
    assert r["n_states"] == 40
    assert rollouts == [max(a4_gate.LENGTHS)]  # un seul déroulé, dont on prend les préfixes
    assert all(r[k] > 0 for k in r if k not in ("id", "tokens", "n_states"))
    assert r["D32"] != r["L32"]
