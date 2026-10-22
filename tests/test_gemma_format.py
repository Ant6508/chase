"""Tests du format des tours de gemma-4 (chase/llm/gemma_format.py) : sans modèle, sans
réseau. Le rendu est comparé aux traces d'A2, versionnées dans results/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from chase.llm import gemma_format as gf

ROOT = Path(__file__).resolve().parents[1]
A2_TRACE = ROOT / "results" / "jalon2_a2" / "trace"


def _a2(n: int | None = None) -> tuple[str, list[dict], list[dict]]:
    system = (A2_TRACE / "system_prompt.txt").read_text(encoding="utf-8")
    tools = json.loads((A2_TRACE / "tools.json").read_text(encoding="utf-8"))
    records = []
    for path in sorted(A2_TRACE.glob("seed_*.jsonl")):
        records += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return system, tools, records[:n] if n else records


# --- rendu du prompt ------------------------------------------------------------

def test_template_is_the_gguf_one_byte_for_byte():
    """Une conversion CRLF (core.autocrlf sous Windows) changerait les prompts."""
    assert gf.template_sha256() == gf.TEMPLATE_SHA256


def test_prompt_opens_the_system_turn_with_thinking_and_ends_on_the_model_turn():
    system, tools, records = _a2(1)
    prompt = gf.render_prompt(system, records[0]["user_prompt"], tools)
    assert prompt.startswith("<bos><|turn>system\n<|think|>\n" + system[:40])
    assert "<|tool>declaration:move{" in prompt
    assert prompt.endswith(records[0]["user_prompt"][-30:] + "<turn|>\n<|turn>model\n")


def test_prompt_of_an_a2_decision_is_frozen():
    """Empreinte du rendu d'une décision d'A2 (seed 3, pas 0, poursuivant 0) : avec le
    vrai tokenizer, ce texte fait exactement les 1 560 tokens comptés par LM Studio
    (`python -m scripts.equivalence check-template`)."""
    system, tools, records = _a2(None)
    first = next(r for r in records if (r["seed"], r["step"], r["pursuer"]) == (3, 0, 0))
    prompt = gf.render_prompt(system, first["user_prompt"], tools)
    assert first["prompt_tokens"] == 1560
    assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == (
        "f5c157663ce03b72d4e75a3005447c853f44f77c6b62b72d0cd287b1ab456c95")


# --- lecture de la réponse ------------------------------------------------------

CALL = ('<|tool_call>call:move{direction:<|"|>NORTH<|"|>,message:{candidates:{C1a:5,K2:0.5},'
        'cible:null,intention:[<|"|>K1<|"|>,<|"|>C4a<|"|>],je_couvre:None,moi:<|"|>C2a.3<|"|>},'
        'reasoning:<|"|>Je vais au nord, vers K1.<|"|>}<tool_call|>')
ARGS = {"direction": "NORTH",
        "message": {"candidates": {"C1a": 5, "K2": 0.5}, "cible": None, "intention": ["K1", "C4a"],
                    "je_couvre": None, "moi": "C2a.3"},
        "reasoning": "Je vais au nord, vers K1."}


def test_completion_gives_the_thinking_and_the_decoded_call():
    turn = gf.parse_completion(gf.THINK_OPEN + "Je pense.\nEncore." + gf.THINK_CLOSE + CALL
                               + "<|tool_response>")
    assert turn == gf.ParsedTurn("Je pense.\nEncore.", "move", ARGS)


def test_completion_without_thinking_still_gives_the_call():
    assert gf.parse_completion(CALL).arguments == ARGS


def test_thinking_cut_by_the_token_budget_has_no_call():
    turn = gf.parse_completion(gf.THINK_OPEN + "je compte les cases, C1a, C2")
    assert (turn.thinking, turn.name, turn.arguments) == ("je compte les cases, C1a, C2", None, None)
    assert turn.error == "pas d'appel d'outil"


def test_unreadable_arguments_are_an_error_not_an_exception():
    turn = gf.parse_completion('<|tool_call>call:move{direction:<|"|>NORTH}<tool_call|>')
    assert (turn.name, turn.arguments) == ("move", None)
    assert turn.error.startswith("arguments illisibles")


def test_closed_thinking_loses_the_line_break_the_template_writes_before_its_end():
    """LM Studio rendait la pensée sans blanc final ; le gabarit écrit un saut de ligne
    avant <channel|>."""
    turn = gf.parse_completion(gf.THINK_OPEN + "Je pense.\n" + gf.THINK_CLOSE + CALL)
    assert turn.thinking == "Je pense."


def test_with_two_calls_the_first_one_wins_like_lm_studio():
    second = CALL.replace("NORTH", "SOUTH")
    assert gf.parse_completion(CALL + second).arguments["direction"] == "NORTH"


def test_degenerate_nesting_is_an_error_not_an_exception():
    turn = gf.parse_completion("<|tool_call>call:move{x:" + "[" * 5000 + "]" * 5000 + "}<tool_call|>")
    assert turn.arguments is None and turn.error.startswith("arguments illisibles")


@pytest.mark.parametrize("text, value", [
    ("{a:true,b:false,c:null}", {"a": True, "b": False, "c": None}),
    ("{a:True,b:False,c:None}", {"a": True, "b": False, "c": None}),
    ('{<|"|>C7g<|"|>:100}', {"C7g": 100}),
    ("{x:-3,y:2.5,z:1e3}", {"x": -3, "y": 2.5, "z": 1000.0}),
    ("{l:[],o:{},n:[[1],[2,3]]}", {"l": [], "o": {}, "n": [[1], [2, 3]]}),
    ('{s:<|"|>a, b: {c}<|"|>}', {"s": "a, b: {c}"}),
])
def test_native_syntax_values(text, value):
    assert gf.parse_arguments(text) == value


@pytest.mark.parametrize("text", ["{a:}", "{a:1", '{a:<|"|>x}', "[1]", "{a:1}x"])
def test_malformed_arguments_raise_value_error(text):
    with pytest.raises(ValueError):
        gf.parse_arguments(text)


def test_reading_inverts_the_template_on_a2_calls():
    """Le gabarit sérialise un appel d'outil comme le modèle l'écrit ; la lecture doit
    redonner les arguments décodés par LM Studio."""
    system, tools, records = _a2(None)
    records = [r for r in records if r["raw_arguments"]][:200]
    for r in records:
        args = json.loads(r["raw_arguments"])
        conv = [{"role": "system", "content": system}, {"role": "user", "content": r["user_prompt"]},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "move", "arguments": args}}]}]
        full = gf.template().render(messages=conv, tools=tools, add_generation_prompt=False,
                                    enable_thinking=True, bos_token=gf.BOS)
        call = full[full.index(gf.CALL_OPEN):full.index(gf.CALL_CLOSE) + len(gf.CALL_CLOSE)]
        turn = gf.parse_completion(gf.THINK_OPEN + r["thinking"] + "\n" + gf.THINK_CLOSE + call)
        assert (turn.name, turn.arguments, turn.thinking) == ("move", args, r["thinking"])


# --- reconstruction d'un tour (sous-projet 2) ------------------------------------

@pytest.mark.parametrize("value, text", [
    (None, "null"), (True, "true"), (False, "false"), (3, "3"), (2.5, "2.5"),
    ("C2a.3", '<|"|>C2a.3<|"|>'), ([], "[]"), ({}, "{}"),
    ({"C12b": 4, "C7a": 1}, "{C12b:4,C7a:1}"),  # l'ordre des clés est gardé, pas trié
])
def test_values_are_written_like_the_model_writes_them(value, text):
    assert gf.format_value(value) == text


def test_a_value_of_unknown_type_is_refused():
    with pytest.raises(TypeError, match="valeur"):
        gf.format_value(object())
    with pytest.raises(TypeError, match="valeur"):
        gf.format_value(b"x")


def test_a_rebuilt_turn_reads_back_as_its_thinking_and_arguments():
    text, start = gf.completion_text("Je pense.\nEncore.", ARGS)
    # le modèle écrit null, là où CALL a le None du gabarit du GGUF
    assert text == gf.THINK_OPEN + "Je pense.\nEncore." + gf.THINK_CLOSE + CALL.replace("None", "null")
    assert gf.parse_completion(text) == gf.ParsedTurn("Je pense.\nEncore.", "move", ARGS)
    assert text[:start].endswith(",message:") and text[start:].startswith("{candidates:")


@pytest.mark.parametrize("order", [("message", "direction", "reasoning"),
                                   ("reasoning", "direction", "message")])
def test_the_message_value_is_found_whatever_the_order_of_the_arguments(order):
    args = {k: ARGS[k] for k in order}
    text, start = gf.completion_text("", args)
    assert list(gf.parse_completion(text).arguments) == list(order)
    assert text[start:].startswith(gf.format_value(ARGS["message"]))


def test_a_turn_without_message_has_no_message_position():
    assert gf.completion_text("x", {"direction": "STAY", "reasoning": "r"})[1] is None


def test_slot_prompt_puts_the_fillers_between_the_two_halves():
    ids, start = gf.encode_with_slot(lambda t: [ord(c) for c in t], "ab<S>cd", "<S>", 3, 0)
    assert (ids, start) == ([97, 98, 0, 0, 0, 99, 100], 2)


@pytest.mark.parametrize("text", ["abcd", "a<S>b<S>c"])
def test_slot_prompt_needs_exactly_one_marker(text):
    with pytest.raises(ValueError, match="marqueur"):
        gf.encode_with_slot(lambda t: list(t), text, "<S>", 3, 0)
