"""Tests du client transformers (chase/llm/hf_client.py) sur un faux moteur : sans torch,
sans modèle. Le faux moteur code un caractère par token."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from chase.llm.client import move_tool
from chase.llm.config import LLMConfig
from chase.llm.gemma_format import CALL_CLOSE, CALL_OPEN, THINK_CLOSE, THINK_OPEN, render_prompt
from chase.llm.hf_client import TransformersClient
from chase.llm.message import A2_SPEC
from chase.moves import Move

CFG = LLMConfig(max_tokens=5600)
MSG = ('{candidates:{C1a:5},cible:null,intention:[<|"|>K1<|"|>],je_couvre:null,'
       'moi:<|"|>C2a.3<|"|>}')


def _call(direction="NORTH", message=MSG):
    body = f'direction:<|"|>{direction}<|"|>'
    if message is not None:
        body += f",message:{message}"
    return f'{CALL_OPEN}call:move{{{body},reasoning:<|"|>vers K1<|"|>}}{CALL_CLOSE}'


class FakeEngine:
    """Rend les réponses données, dans l'ordre ; garde les prompts reçus."""

    def __init__(self, *answers: tuple[str, str]):
        self.answers = list(answers)
        self.prompts: list[list[int]] = []
        self.budgets: list[int] = []
        self.slots: list = []

    pad_id = 0

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def generate(self, prompt_ids, max_new_tokens, slot=None):
        self.prompts.append(prompt_ids)
        self.slots.append(slot)
        self.budgets.append(max_new_tokens)
        text, finish = self.answers.pop(0)
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(ids=self.encode(text), finish_reason=finish)


def test_valid_answer_gives_the_move_the_message_and_the_exact_tokens():
    text = THINK_OPEN + "je réfléchis" + THINK_CLOSE + _call()
    engine = FakeEngine((text, "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user", message_spec=A2_SPEC)
    assert (result.move, result.fallback, result.retries) == (Move.NORTH, False, 0)
    assert result.thinking == "je réfléchis"
    assert result.reasoning == "vers K1"
    assert result.message == {"candidates": {"C1a": 5}, "cible": None, "intention": ["K1"],
                              "je_couvre": None, "moi": "C2a.3"}
    assert result.finish_reason == "tool_calls"
    assert result.completion_ids == engine.encode(text)
    assert result.completion_tokens == len(text) + 1  # le token d'arrêt, compté comme LM Studio


def test_prompt_is_the_gguf_template_with_the_tool_of_the_arm():
    engine = FakeEngine((_call(), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user", message_spec=A2_SPEC)
    expected = engine.encode(render_prompt("sys", "user", [move_tool(A2_SPEC)]))
    assert engine.prompts == [expected]
    assert result.prompt_tokens == len(expected)


def test_answer_without_a_call_is_retried_then_falls_back():
    engine = FakeEngine(*[(THINK_OPEN + "rien" + THINK_CLOSE + "Je ne sais pas.", "stop")] * 3)
    result = TransformersClient(CFG, engine).decide("sys", "user")
    assert (result.move, result.fallback, result.retries) == (Move.STAY, True, 2)
    assert result.attempt_errors == ["réponse sans appel d'outil valide (finish_reason=stop)"] * 3
    assert result.thinking == "rien"
    assert len(engine.prompts) == 3


def test_answer_cut_by_the_budget_says_length():
    engine = FakeEngine((THINK_OPEN + "trop long", "length"), (_call("EAST", None), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user")
    assert result.move == Move.EAST and result.retries == 1
    assert result.attempt_errors == ["réponse sans appel d'outil valide (finish_reason=length)"]


def test_unknown_direction_is_a_failed_attempt():
    engine = FakeEngine((_call("UP", None), "stop"), (_call("WEST", None), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user")
    assert result.move == Move.WEST and result.retries == 1


def test_invalid_message_is_retried_like_lm_studio():
    bad = '{moi:<|"|>C2a.3<|"|>}'
    engine = FakeEngine((_call(message=bad), "stop"), (_call(), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user", message_spec=A2_SPEC)
    assert result.retries == 1 and not result.fallback
    assert result.attempt_errors[0].startswith("message invalide : ")


def test_engine_failure_is_a_failed_attempt_not_an_exception():
    engine = FakeEngine((RuntimeError("CUDA error"), ""), (_call("SOUTH", None), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user")
    assert result.move == Move.SOUTH and result.retries == 1
    assert result.attempt_errors == ["génération en échec : RuntimeError('CUDA error')"]


def test_message_is_ignored_outside_the_channel():
    engine = FakeEngine((_call(), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user")
    assert result.message is None and not result.fallback


def test_the_token_budget_is_the_one_of_the_config():
    engine = FakeEngine((_call(), "stop"))
    TransformersClient(CFG, engine).decide("sys", "user")
    assert engine.budgets == [5600]


def test_raw_arguments_are_compact_json_like_lm_studio():
    engine = FakeEngine((_call("EAST", None), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user")
    assert result.raw_arguments == '{"direction":"EAST","reasoning":"vers K1"}'


def test_an_exception_after_generation_is_a_failed_attempt(monkeypatch):
    import chase.llm.hf_client as hf
    calls = []
    real = hf.accept_message

    def boom(args, spec):
        calls.append(1)
        if len(calls) == 1:
            raise RecursionError("trop profond")
        return real(args, spec)

    monkeypatch.setattr(hf, "accept_message", boom)
    engine = FakeEngine((_call("NORTH", None), "stop"), (_call("WEST", None), "stop"))
    result = TransformersClient(CFG, engine).decide("sys", "user")
    assert result.move == Move.WEST and result.retries == 1
    assert result.attempt_errors == ["réponse illisible : RecursionError('trop profond')"]


# --- A4 : decide_latent (sous-projet 2) -----------------------------------------

class FakeLatent:
    """Ce que decide_latent lit d'un tenseur (ndim, shape, len), sans torch ; le faux moteur
    ne lit pas les vecteurs."""

    def __init__(self, *shape):
        self.shape, self.ndim = shape, len(shape)

    def __len__(self):
        return self.shape[0]


def test_latent_decision_injects_the_vectors_in_place_of_the_slot():
    from chase.llm.prompts import LATENT_SLOT
    engine = FakeEngine((_call(), "stop"))
    latent = FakeLatent(3, 4)  # trois vecteurs
    user = f"perception\n\nMessage :\n{LATENT_SLOT}"
    result = TransformersClient(CFG, engine).decide_latent("sys", user, latent)
    text = render_prompt("sys", user, [move_tool(A2_SPEC)])
    before, _, after = text.partition(LATENT_SLOT)
    assert engine.prompts == [engine.encode(before) + [0] * 3 + engine.encode(after)]
    assert engine.slots == [(len(before), latent)]
    assert result.move == Move.NORTH and result.message is None and not result.fallback


def test_a_latent_of_the_wrong_shape_stops_the_program_before_any_attempt():
    """Levée dans le moteur, l'erreur serait une « génération en échec » : la décision
    finirait en repli au lieu de faire planter le programme."""
    from chase.llm.prompts import LATENT_SLOT
    user = f"Message :\n{LATENT_SLOT}"
    engine = FakeEngine((_call(), "stop"))
    for bad in (FakeLatent(3), FakeLatent(1, 3, 4), [[0.5] * 4] * 3):
        with pytest.raises(ValueError, match="latent"):
            TransformersClient(CFG, engine).decide_latent("sys", user, bad)
    engine.model = SimpleNamespace(config=SimpleNamespace(hidden_size=8))  # un vrai moteur
    with pytest.raises(ValueError, match="latent"):
        TransformersClient(CFG, engine).decide_latent("sys", user, FakeLatent(3, 4))
    assert engine.prompts == []
    result = TransformersClient(CFG, engine).decide_latent("sys", user, FakeLatent(3, 8))
    assert not result.fallback and len(engine.prompts) == 1


def test_latent_decision_without_latent_is_a_plain_a2_prompt():
    engine = FakeEngine((_call(), "stop"))
    TransformersClient(CFG, engine).decide_latent("sys", "user")
    assert engine.prompts == [engine.encode(render_prompt("sys", "user", [move_tool(A2_SPEC)]))]
    assert engine.slots == [None]


def test_latent_marker_without_latent_is_refused():
    from chase.llm.prompts import LATENT_SLOT
    engine = FakeEngine((_call(), "stop"))
    with pytest.raises(ValueError, match="marqueur"):
        TransformersClient(CFG, engine).decide_latent("sys", f"Message :\n{LATENT_SLOT}")
    assert engine.prompts == []


def test_latent_decision_accepts_any_message_but_requires_one():
    """Validation d'A4 : un message hors schéma passe, un appel sans message est relancé."""
    engine = FakeEngine((_call(message=None), "stop"), (_call(message='<|"|>libre<|"|>'), "stop"))
    result = TransformersClient(CFG, engine).decide_latent("sys", "user")
    assert result.retries == 1 and not result.fallback
    assert result.attempt_errors == ["message invalide : pas d'argument `message`"]
