"""Format des tours de gemma-4-12B-it : rendu du prompt, lecture de la réponse.

Le gabarit est celui que LM Studio a utilisé pour toutes les campagnes du jalon 2 :
`tokenizer.chat_template` du GGUF lmstudio-community/gemma-4-12B-it-GGUF
(gemma-4-12B-it-Q6_K.gguf), copié octet pour octet dans gemma4_chat_template.jinja.
Le gabarit actuel du dépôt google/gemma-4-12B-it rend autrement l'outil d'A2 (types
multiples comme ["string", "null"]). Rendu avec la pensée activée, celui-ci redonne
exactement les prompt_tokens des traces d'A1bis, A2 et A3
(`python -m scripts.equivalence check-template`).

Une réponse a la forme
    <|channel>thought\\n PENSÉE <channel|> <|tool_call>call:move{ARGUMENTS}<tool_call|>
où ARGUMENTS suit la syntaxe native de Gemma 4 : clés sans guillemets, chaînes entre
<|"|>, clés triées par ordre alphabétique par le gabarit.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATE_PATH = Path(__file__).with_name("gemma4_chat_template.jinja")
TEMPLATE_SHA256 = "031f45711a263bdb0b9642fdba78e2cdf6990d6d965a0873aae05da49682d0ec"

BOS = "<bos>"
THINK_OPEN = "<|channel>thought\n"
THINK_CLOSE = "<channel|>"
CALL_OPEN = "<|tool_call>"
CALL_CLOSE = "<tool_call|>"
QUOTE = '<|"|>'
# fin de génération : <eos>, <|tool_response> (après un appel d'outil), <turn|>
STOP_TOKENS = ("<eos>", "<|tool_response>", "<turn|>")

_CALL = re.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", re.DOTALL)
_template = None


def _raise(message: str):
    raise ValueError(message)


def template():
    """Le gabarit compilé (une fois). Même environnement que transformers : bac à
    sable, trim_blocks et lstrip_blocks, `raise_exception`."""
    global _template
    if _template is None:
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[loopcontrols])
        env.globals["raise_exception"] = _raise
        _template = env.from_string(TEMPLATE_PATH.read_text(encoding="utf-8"))
    return _template


def template_sha256() -> str:
    return hashlib.sha256(TEMPLATE_PATH.read_bytes()).hexdigest()


def render_prompt(system: str, user: str, tools: list[dict]) -> str:
    """Le prompt de génération d'une décision, <bos> compris, pensée activée : ce que
    LM Studio envoyait au modèle."""
    return template().render(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        tools=tools, add_generation_prompt=True, enable_thinking=True, bos_token=BOS)


@dataclass(frozen=True)
class ParsedTurn:
    thinking: str            # pensée, sans les balises ; vide s'il n'y en a pas
    name: str | None         # nom de l'outil appelé, None sans appel lisible
    arguments: dict | None   # arguments décodés, None sans appel lisible
    error: str = ""          # pourquoi l'appel n'est pas lisible


def parse_completion(text: str) -> ParsedTurn:
    """Lit une réponse décodée avec ses tokens spéciaux. Ne lève jamais."""
    thinking = ""
    rest = text
    if rest.startswith(THINK_OPEN):
        body = rest[len(THINK_OPEN):]
        end = body.find(THINK_CLOSE)
        thinking, rest = (body, "") if end < 0 else (body[:end].strip(), body[end + len(THINK_CLOSE):])
    m = _CALL.search(rest)
    if m is None:
        return ParsedTurn(thinking, None, None, "pas d'appel d'outil")
    try:
        args = parse_arguments("{" + m.group(2) + "}")
    except (ValueError, RecursionError) as exc:  # imbrication dégénérée : illisible, pas une exception
        return ParsedTurn(thinking, m.group(1), None, f"arguments illisibles : {exc}")
    return ParsedTurn(thinking, m.group(1), args)


class _Reader:
    """Lecture récursive de la syntaxe native : objets à clés nues (ou entre <|"|>),
    listes, chaînes entre <|"|>, nombres, true, false, null. Syntaxe compacte, celle
    qu'écrit le gabarit : les blancs ne sont tolérés qu'autour des clés nues ; ailleurs,
    l'appel est illisible et le client relance."""

    _NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
    _BARE_KEY = re.compile(r"[^:{}\[\],<]+")

    def __init__(self, s: str):
        self.s, self.i = s, 0

    def fail(self, what: str):
        raise ValueError(f"{what} à la position {self.i}")

    def peek(self, token: str) -> bool:
        return self.s.startswith(token, self.i)

    def eat(self, token: str):
        if not self.peek(token):
            self.fail(f"« {token} » attendu")
        self.i += len(token)

    def string(self) -> str:
        self.eat(QUOTE)
        end = self.s.find(QUOTE, self.i)
        if end < 0:
            self.fail("chaîne non fermée")
        out, self.i = self.s[self.i:end], end + len(QUOTE)
        return out

    def key(self) -> str:
        if self.peek(QUOTE):
            return self.string()
        m = self._BARE_KEY.match(self.s, self.i)
        if m is None:
            self.fail("clé attendue")
        self.i = m.end()
        return m.group(0).strip()

    def value(self):
        if self.peek("{"):
            self.i += 1
            out = {}
            if self.peek("}"):
                self.i += 1
                return out
            while True:
                k = self.key()
                self.eat(":")
                out[k] = self.value()
                if self.peek(","):
                    self.i += 1
                    continue
                self.eat("}")
                return out
        if self.peek("["):
            self.i += 1
            items = []
            if self.peek("]"):
                self.i += 1
                return items
            while True:
                items.append(self.value())
                if self.peek(","):
                    self.i += 1
                    continue
                self.eat("]")
                return items
        if self.peek(QUOTE):
            return self.string()
        # le gabarit du GGUF écrit None à la Python (true et false restent en minuscules) ;
        # le gabarit canonique de Gemma 4 écrit null : on accepte aussi None, True et False
        for word, val in (("true", True), ("false", False), ("null", None),
                          ("True", True), ("False", False), ("None", None)):
            if self.peek(word):
                self.i += len(word)
                return val
        m = self._NUMBER.match(self.s, self.i)
        if m is None:
            self.fail("valeur attendue")
        self.i = m.end()
        text = m.group(0)
        return float(text) if any(c in text for c in ".eE") else int(text)


def parse_arguments(s: str) -> dict:
    """Arguments d'un appel natif, accolades comprises. Lève ValueError."""
    r = _Reader(s)
    out = r.value()
    if r.i != len(s):
        r.fail("texte en trop")
    if not isinstance(out, dict):
        raise ValueError("les arguments ne sont pas un objet")
    return out


# --- reconstruction d'un tour (jalon 3, A4, sous-projet 2) ----------------------

def format_value(value) -> str:
    """Une valeur dans la syntaxe native, telle que le modèle l'écrit : clés nues, chaînes
    entre <|"|>, null, true et false en minuscules (le gabarit du GGUF, lui, écrirait None)."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{format_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(format_value(v) for v in value) + "]"
    if isinstance(value, str):
        return QUOTE + value + QUOTE
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    raise TypeError(f"valeur de type {type(value).__name__} non écrivable dans la syntaxe native")


def completion_text(thinking: str, arguments: dict, name: str = "move") -> tuple[str, int | None]:
    """Le tour d'une décision de LM Studio, reconstruit à partir de sa pensée et de ses
    arguments décodés (`raw_arguments`, dont l'ordre des clés est celui qu'a écrit le
    modèle), sans le token d'arrêt. Rend aussi la position, dans ce texte, du premier
    caractère de la valeur de `message` (None sans `message`). C'est une position en
    caractères, pas en tokens : avec le tokenizer de gemma-4, le premier token de la valeur
    est `:{`, à cheval sur la clé et la valeur (ou `<|"|>` pour un message écrit en
    chaîne). Il faut donc passer par `char_to_token`, et ne jamais couper le texte à cet
    endroit.

    Sur les 198 réponses bf16 du test d'équivalence, le texte reconstruit est celui des
    tokens générés dans 194 cas : les 4 autres répètent une clé de `candidates`, que le
    décodage JSON fusionne."""
    head = THINK_OPEN + thinking + THINK_CLOSE + CALL_OPEN + f"call:{name}" + "{"
    parts, start, pos = [], None, len(head)
    for k, v in arguments.items():
        key = ("," if parts else "") + f"{k}:"
        if k == "message":
            start = pos + len(key)
        value = format_value(v)
        parts.append(key + value)
        pos += len(key) + len(value)
    return head + "".join(parts) + "}" + CALL_CLOSE, start


def encode_with_slot(encode, text: str, slot: str, m: int, filler: int) -> tuple[list[int], int]:
    """Les tokens d'un prompt dont le marqueur `slot` reçoit m vecteurs : le texte d'avant
    le marqueur, m tokens de remplissage que le moteur remplace par les vecteurs, puis le
    texte d'après. Rend aussi l'indice du premier vecteur. Le marqueur doit figurer une
    fois exactement. `encode` ne doit ajouter aucun token spécial : le texte porte déjà
    <bos>."""
    before, found, after = text.partition(slot)
    if not found or slot in after:
        raise ValueError("le prompt doit contenir le marqueur d'emplacement une fois")
    head = encode(before)
    return head + [filler] * m + encode(after), len(head)
