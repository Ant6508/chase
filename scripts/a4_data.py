"""Données maîtres d'A4 (jalon 3, sous-projet 2) : les paires émetteur et récepteur tirées
des traces d'A2, et le cache des états de l'émetteur. Spec :
docs/superpowers/specs/2026-10-15-jalon3-a4-design.md, § Les données maîtres, § Le lien externe.

    python -m scripts.a4_data check-reconstruction [--trace results/jalon2_a2/trace]
    python -m scripts.a4_data examples --trace T --out E
    python -m scripts.a4_data cache --examples E --trace T --out DIR [--hf-model M]
    python -m scripts.a4_data compare --a2 results/jalon2_a2 --master results/jalon3_a4_maitre

Les données maîtres ont été générées sur LM Studio (débit de la pile bf16 sous le seuil,
results/jalon3_a4_equivalence.md) : les tours sont reconstruits à partir de la pensée et des
arguments décodés de la trace (`gemma_format.completion_text`). `check-reconstruction`
mesure, avec le vrai tokenizer, la part des tours reconstruits qui font exactement le nombre
de tokens que LM Studio a compté.

Un exemple est une paire : le tour de l'émetteur au pas t, et la réponse complète du
récepteur au pas t + 1, qui avait reçu le message texte de ce tour. Le découpage se fait par
seed : les 6 dernières seeds servent à la validation.

`cache` calcule, sur la pile bf16, au plus 128 états de l'émetteur par exemple
(`latent.sender_states`) : un fichier safetensors par seed, écrit d'un coup ; une reprise
saute les seeds déjà écrites, après avoir vérifié qu'elles portent les mêmes exemples et la
même règle.

**La plage des états** (spec : « les 128 premiers tokens de la valeur de `message` ») : on
ne garde que les états dont le contexte s'arrête dans la valeur, des positions `cut - 1`
(le préfixe, comme au déroulé) au dernier token de la valeur inclus, 128 au plus. Une
valeur courte (33 tokens au minimum, 174 en médiane dans A2) donne donc moins de 128
états : prendre les 128 déborderait sur `,reasoning:…`, que le récepteur ne reçoit pas en
texte (34 % des exemples d'A2 avec la règle précédente).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from chase.llm.gemma_format import completion_text, encode_with_slot, format_value, render_prompt
from chase.llm.prompts import LATENT_SLOT
from scripts.equivalence import read_trace

VAL_SEEDS = 6
STATES = 128     # états de l'émetteur gardés par exemple : la plus grande longueur du balayage
HF_MODEL_DIR = "/workspace/models/gemma-4-12B-it"


# --- tours ----------------------------------------------------------------------

def turn(record: dict) -> tuple[str, int | None]:
    """Le tour reconstruit d'une décision de la trace, et la position de la valeur de
    `message` dans ce texte."""
    return completion_text(record["thinking"], json.loads(record["raw_arguments"]))


def check_reconstruction(records: list[dict], tokenizer) -> tuple[int, Counter]:
    """(décisions comparées, écarts) : écart = tokens du tour reconstruit, token d'arrêt
    compris, moins les tokens comptés par LM Studio."""
    gaps: Counter = Counter()
    for r in records:
        if r["fallback"] or not r["completion_tokens"]:
            continue
        n = len(tokenizer.encode(turn(r)[0], add_special_tokens=False).ids) + 1
        gaps[n - r["completion_tokens"]] += 1
    return sum(gaps.values()), gaps


# --- paires ---------------------------------------------------------------------

def split_seeds(records: list[dict], val_seeds: int = VAL_SEEDS) -> tuple[set[int], set[int]]:
    """(seeds d'entraînement, seeds de validation) : les `val_seeds` dernières valident."""
    seeds = sorted({r["seed"] for r in records})
    if val_seeds > 0 and len(seeds) <= val_seeds:  # sinon, aucune seed d'entraînement, sans bruit
        raise ValueError(f"{len(seeds)} seeds : il en faut plus que les {val_seeds} de validation")
    cut = len(seeds) - val_seeds
    return set(seeds[:cut]), set(seeds[cut:])


def pairs(records: list[dict], val_seeds: int = VAL_SEEDS) -> list[dict]:
    """Les paires (émetteur au pas t, récepteur au pas t + 1) d'une trace d'A2, dans l'ordre
    des seeds. On écarte un récepteur en repli (pas de réponse à imiter) et un émetteur en
    repli ou sans message (rien à transmettre)."""
    by = {(r["seed"], r["step"], r["pursuer"]): r for r in records}
    _, val = split_seeds(records, val_seeds)
    out = []
    for r in sorted(records, key=lambda r: (r["seed"], r["step"], r["pursuer"])):
        if r["step"] == 0 or r["fallback"]:
            continue
        s = by.get((r["seed"], r["step"] - 1, 1 - r["pursuer"]))
        if s is None or s["fallback"] or s["message_out"] is None:
            if r["message_in"] is not None:  # un message reçu sans émetteur : trace incohérente
                raise ValueError(f"seed {r['seed']}, pas {r['step']} : message reçu, mais aucun message émis")
            continue
        if r["message_in"] != s["message_out"]:
            raise ValueError(f"seed {r['seed']}, pas {r['step']} : le message reçu n'est pas celui émis")
        out.append({
            "id": f"{r['seed']}-{r['step']}-{r['pursuer']}", "seed": r["seed"], "step": r["step"],
            "receiver": r["pursuer"], "split": "val" if r["seed"] in val else "train",
            "message": r["message_in"],
            "sender": {k: s[k] for k in ("user_prompt", "thinking", "raw_arguments")},
            "receiver_turn": {k: r[k] for k in ("user_prompt", "thinking", "raw_arguments", "move")},
        })
    return out


def turns(records: list[dict], seeds: set[int]) -> list[dict]:
    """Les décisions sans repli des seeds données : les données du lien interne."""
    return [r for r in records if r["seed"] in seeds and not r["fallback"] and r["raw_arguments"]]


# --- tokens ---------------------------------------------------------------------

def sender_tokens(tokenizer, system: str, tools: list[dict], sender: dict) -> tuple[list[int], int, int]:
    """(ids, cut, end) : les tokens du tour complet de l'émetteur (prompt et réponse
    reconstruite), l'indice du premier token de la valeur de `message` (la coupure), et
    l'indice qui suit son dernier token. Les états gardés vont de `cut - 1` à `end - 1` :
    leur contexte s'arrête dans la valeur. À une virgule près : le dernier token d'une valeur
    objet est « }, », où le tokenizer réunit l'accolade et la virgule qui suit."""
    prompt = render_prompt(system, sender["user_prompt"], tools)
    completion, start = turn(sender)
    if start is None:
        raise ValueError("ce tour n'a pas d'argument `message`")
    encoding = tokenizer.encode(prompt + completion, add_special_tokens=False)
    # la valeur telle que `completion_text` l'écrit
    value = format_value(json.loads(sender["raw_arguments"])["message"])
    cut = encoding.char_to_token(len(prompt) + start)
    last = encoding.char_to_token(len(prompt) + start + len(value) - 1)
    if cut is None or last is None:
        raise ValueError("la valeur de `message` ne tombe pas sur des tokens du tour")
    return encoding.ids, cut, last + 1


def receiver_tokens(encode, system: str, tools: list[dict], user: str, receiver: dict,
                    m: int = 0, filler: int = 0) -> tuple[list[int], int | None, list[int]]:
    """(prompt, indice du premier vecteur ou None, réponse du maître) du récepteur.
    `user` porte le message texte, son absence, ou LATENT_SLOT ; dans ce dernier cas, le
    prompt garde m tokens de remplissage à la place des vecteurs."""
    text = render_prompt(system, user, tools)
    target = encode(turn(receiver)[0])
    if LATENT_SLOT not in user:
        return encode(text), None, target
    ids, start = encode_with_slot(encode, text, LATENT_SLOT, m, filler)
    return ids, start, target


# --- cache des états de l'émetteur ----------------------------------------------

def cache(examples: list[dict], system: str, tools: list[dict], tokenizer, model, out_dir: str) -> int:
    """Écrit `states_<seed>.safetensors` pour chaque seed absente de `out_dir` : les états
    (k, STATES, H) en bf16, complétés de zéros, et la longueur utile de chacun (la plage de
    `sender_tokens`, STATES au plus). Une seed déjà écrite n'est réutilisée que si elle porte
    les mêmes exemples et la même règle. Rend le nombre de seeds écrites."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from chase.llm.latent import sender_states

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for seed in sorted({e["seed"] for e in examples}):
        path = out / f"states_{seed}.safetensors"
        group = [e for e in examples if e["seed"] == seed]
        metadata = {"ids": json.dumps([e["id"] for e in group]), "states": str(STATES), "range": "valeur"}
        if path.exists():
            with safe_open(str(path), framework="pt") as f:
                old = f.metadata()
            if {k: old.get(k) for k in metadata} != metadata:
                raise ValueError(f"seed {seed} : {path} a été écrit pour d'autres exemples ou une autre "
                                 "règle ; changer de dossier de cache")
            continue
        states = torch.zeros(len(group), STATES, model.config.hidden_size, dtype=torch.bfloat16)
        lengths = torch.zeros(len(group), dtype=torch.int64)
        for k, e in enumerate(group):
            ids, cut, end = sender_tokens(tokenizer, system, tools, e["sender"])
            h = sender_states(model, ids, cut, min(STATES, end - cut + 1))
            states[k, :len(h)] = h.to("cpu", torch.bfloat16)
            lengths[k] = len(h)
        tmp = path.with_suffix(".tmp")
        save_file({"states": states, "lengths": lengths}, str(tmp), metadata=metadata)
        os.replace(tmp, path)  # un fichier présent est complet
        written += 1
        print(f"seed {seed} : {len(group)} exemples", flush=True)
    return written


def load_cache(cache_dir: str) -> dict:
    """id d'exemple -> états utiles (longueur, H), en bf16 sur CPU."""
    from safetensors import safe_open

    out = {}
    for path in sorted(Path(cache_dir).glob("states_*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            ids = json.loads(f.metadata()["ids"])
            states, lengths = f.get_tensor("states"), f.get_tensor("lengths")
        for k, i in enumerate(ids):
            out[i] = states[k, :int(lengths[k])].clone()  # sinon, chaque tranche retient tout le fichier
    return out


# --- comparaison non appariée avec A2 (le bonus de la spec) ----------------------

def arm_summary(run_dir: str) -> dict:
    """Agrégats d'un run d'A2 : journal (captures) et trace (pensée, replis, relances). La
    pensée moyenne porte sur les décisions jouées, sans les replis : 2 455 tokens pour A2,
    dont le rapport donne 2 528, replis compris."""
    d = Path(run_dir)
    journal = [json.loads(l) for l in (d / "journal.jsonl").read_text(encoding="utf-8").splitlines()
               if l.strip()]
    _, _, records = read_trace(str(d / "trace"))
    played = [r for r in records if not r["fallback"]]
    return {
        "episodes": len(journal), "captures": sum(r["captured"] for r in journal),
        "decisions": len(records), "fallbacks": len(records) - len(played),
        "retried": sum(r["retries"] > 0 for r in records),
        "thinking": sum(r["thinking_tokens"] for r in played) / max(1, len(played)),
        "message_tokens": (sum(r["message_tokens"] for r in played if r["message_out"])
                           / max(1, sum(1 for r in played if r["message_out"]))),
    }


def _fr(x: float, digits: int) -> str:
    """Un nombre en notation française : virgule décimale."""
    return f"{x:.{digits}f}".replace(".", ",")


def _share(k: int, n: int) -> str:
    return f"{k} ({_fr(100 * k / n, 1)} %)" if n else f"{k} (—)"


def compare_table(a2: dict, master: dict) -> str:
    rows = [("Captures", lambda s: f"{s['captures']} / {s['episodes']}"),
            ("Décisions", lambda s: str(s["decisions"])),
            ("Replis", lambda s: _share(s["fallbacks"], s["decisions"])),
            ("Décisions relancées", lambda s: _share(s["retried"], s["decisions"])),
            ("Pensée moyenne (tokens)", lambda s: _fr(s["thinking"], 0)),
            ("Positions par message", lambda s: _fr(s["message_tokens"], 0))]
    lines = ["| | A2 | Données maîtres |", "|---|---|---|"]
    lines += [f"| {name} | {f(a2)} | {f(master)} |" for name, f in rows]
    return "\n".join(lines)


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-reconstruction")
    p.add_argument("--trace", default="results/jalon2_a2/trace")
    p = sub.add_parser("examples")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("cache")
    p.add_argument("--examples", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hf-model", default=HF_MODEL_DIR)
    p = sub.add_parser("compare")
    p.add_argument("--a2", default="results/jalon2_a2")
    p.add_argument("--master", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "check-reconstruction":
        from chase.llm.message import load_tokenizer
        _, _, records = read_trace(args.trace)
        compared, gaps = check_reconstruction(records, load_tokenizer())
        print(f"{compared} tours, {gaps[0]} au compte exact de LM Studio "
              f"({100 * gaps[0] / compared:.1f} %) ; écarts les plus fréquents : {gaps.most_common(6)}")
        return 0
    if args.cmd == "examples":
        _, _, records = read_trace(args.trace)
        examples = pairs(records)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
                                  encoding="utf-8")
        n_val = sum(e["split"] == "val" for e in examples)
        print(f"{len(examples)} exemples : {len(examples) - n_val} d'entraînement, {n_val} de validation")
        return 0
    if args.cmd == "cache":
        from tokenizers import Tokenizer

        from chase.llm.latent import load_frozen
        system, tools, _ = read_trace(args.trace)
        tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
        written = cache(_jsonl(args.examples), system, tools, tokenizer, load_frozen(args.hf_model),
                        args.out)
        print(f"{written} seeds écrites dans {args.out}")
        return 0
    print(compare_table(arm_summary(args.a2), arm_summary(args.master)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
