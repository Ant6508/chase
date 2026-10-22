"""La porte hors ligne d'A4 (jalon 3, sous-projet 2). Spec :
docs/superpowers/specs/2026-10-15-jalon3-a4-design.md, § La porte hors ligne.

    python -m scripts.a4_gate select --out results/jalon3_a4_porte/situations.jsonl
    python -m scripts.a4_gate ce --examples E --trace T --cache C --links L --out O
    python -m scripts.a4_gate replay --situations S --links L --out O --concurrency 16
    python -m scripts.a4_gate report --situations S --replay O --ce C --links L \\
        [--master results/jalon3_a4_maitre] --out results/jalon3_a4_porte.md

**Le message latent** est celui de la campagne (spec, § L'émetteur) : depuis le tour de
l'émetteur coupé avant la valeur de `message`, m pas de déroulé latent par le lien interne
(`latent_rollout`), puis les deux liens (`Messenger.from_turn`). Les états lus en teacher
forcing ne sont que la cible de l'entraînement du lien externe : la porte prédit le
comportement de la campagne, donc elle passe par le déroulé.

**Mesure 1, l'entropie croisée** (`ce`), sur les exemples de validation des données
maîtres : la perte de la réponse du maître sous T (le JSON d'origine), N (aucun message),
et, pour m = 8, 16, 32, 64 et 128, sous L(m) (les états lus du cache, bornés à la valeur
du message : parfois moins de m vecteurs, d'où `n_states`) et sous D(m) (le déroulé,
toujours m vecteurs) ; enfin M (à m = 32, les états lus d'un autre exemple). L et D côte à
côte mesurent, sans génération, l'écart entre l'entraînement et l'inférence. Elle donne la
part de l'écart récupérée, R(m) = (CE_N − CE_X) / (CE_N − CE_T). Diagnostic, hors de la
règle.

**Mesure 2, le comportement** (`select`, `replay`). Les 203 situations de la campagne A2 où
seul le coéquipier voyait la cible au pas précédent (mesure (b) de msg_usage.py) : le
récepteur ne la voit ni au pas t ni au pas t − 1, et son coéquipier la voyait au pas t − 1.
Chacune est rejouée sous T, N et L(32), en appels entrelacés, sur la pile bf16, avec la
validation d'A4 dans les trois conditions (`TransformersClient.decide_latent`). Le tour de
l'émetteur est reconstruit à partir de la trace. On compte les coups qui rapprochent de la
case où le coéquipier voyait la cible. `replay` reprend un fichier interrompu ; une décision
perdue sur une panne de la pile n'est pas écrite (comme `scripts.equivalence replay`), un
repli du modèle l'est.

**Les métas.** `ce` et `replay` notent leurs conditions dans `<out>.meta.json` avant de
commencer (l'empreinte des liens ; la limite et les seeds de validation, ou la concurrence et
le modèle) : une reprise dans d'autres conditions est refusée, et `report` refuse un fichier
fait avec d'autres liens que ceux qu'il rapporte.

**La règle, fixée d'avance** (`report`). La campagne m = 32 est lancée si :
1. L(32) rapproche plus souvent que N (McNemar exact, bilatéral, p < 0,05) ;
2. L(32) reste à 10 points au plus sous T ;
3. les replis sous L(32) restent sous 5 % des situations, et ne dépassent pas le double de
   ceux de T (un repli isolé est toléré quand T n'en a aucun, comme au test d'équivalence).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from chase.config import ChaseConfig
from chase.env import ChaseEnv
from chase.llm.client import move_tool
from chase.llm.config import LLMConfig
from chase.llm.message import A2_SPEC, count_tokens, load_tokenizer
from chase.llm.prompts import system_prompt, with_message
from chase.moves import Move
from scripts.a4_data import HF_MODEL_DIR, load_cache, receiver_tokens
from scripts.compare_arms import mcnemar_p
from scripts.equivalence import A2_LLM, A2_TRACE, _played_keys, lost, read_trace

CFG = ChaseConfig().replace(max_steps=60, size=15, n_loops=1, min_loop_len=6, min_spawn_dist=6)
CONDITIONS = ("T", "N", "L")
GATE_LENGTH = 32
LENGTHS = (8, 16, 32, 64, 128)


def _visible(record: dict) -> bool:
    """La deuxième ligne de la perception dit si la cible est visible."""
    return not record["perception"].split("\n")[1].startswith("Cible non visible")


def next_cell(g, here: int, move: Move) -> int:
    if move == Move.STAY:
        return here
    return next((n for n in g.neighbors[here] if g.move_between(here, n) == move), here)


# --- les situations -------------------------------------------------------------

def select(records: list[dict], cfg: ChaseConfig = CFG) -> list[dict]:
    """Les situations de la mesure (b) : seul le coéquipier voyait la cible au pas
    précédent. Chacune garde le prompt du récepteur, le tour de l'émetteur et les coups qui
    rapprochent de la case où la cible était vue."""
    by = {(r["seed"], r["step"], r["pursuer"]): r for r in records}
    out, graphs = [], {}
    for r in sorted(records, key=lambda r: (r["seed"], r["step"], r["pursuer"])):
        if r["step"] == 0 or r["fallback"] or _visible(r):
            continue
        i, j = r["pursuer"], 1 - r["pursuer"]
        mine, mate = by[(r["seed"], r["step"] - 1, i)], by[(r["seed"], r["step"] - 1, j)]
        if _visible(mine) or not _visible(mate):
            continue
        if mate["fallback"] or r["message_in"] != mate["message_out"]:
            # jamais dans A2 : un coéquipier qui voit la cible a toujours écrit son message
            raise ValueError(f"seed {r['seed']}, pas {r['step']} : pas de message de l'émetteur")
        if r["seed"] not in graphs:
            env = ChaseEnv(cfg)
            env.reset(seed=r["seed"])
            graphs[r["seed"]] = env.graph
        g = graphs[r["seed"]]
        here, seen = g.index[tuple(r["pos"])], g.index[tuple(mate["target"])]
        closer = [m.name for m in Move if g.dist[next_cell(g, here, m), seen] < g.dist[here, seen]]
        out.append({"seed": r["seed"], "step": r["step"], "pursuer": i,
                    "user_prompt": r["user_prompt"], "message": r["message_in"],
                    "closer": closer, "a2_move": r["move"],
                    "sender": {k: mate[k] for k in ("user_prompt", "thinking", "raw_arguments")}})
    return out


def user_prompt(situation: dict, condition: str) -> str:
    """Le prompt du récepteur sous une condition : T tel quel, N sans message, L avec le
    marqueur d'emplacement des vecteurs."""
    user = situation["user_prompt"]
    if condition == "T":
        return user
    return with_message(user, None, latent=condition == "L")


# --- le message latent ----------------------------------------------------------

class Messenger:
    """Le message latent d'un tour d'émetteur : déroulé latent (ou états donnés), puis les
    deux liens."""

    def __init__(self, model, tokenizer, links_dir: str, system: str, tools: list[dict]):
        from chase.llm import links as lk
        self.model, self.tokenizer, self.system, self.tools = model, tokenizer, system, tools
        h = model.config.hidden_size
        self.inner = lk.load_inner(links_dir, h, model.device)
        self.outer = lk.load_outer(links_dir, h, model.device)

    def from_states(self, states, m: int):
        import torch

        from chase.llm import links as lk
        with torch.no_grad():
            return lk.message(self.inner, self.outer, states.to(self.model.device), m, self.model.dtype)

    def rollout(self, sender: dict, m: int):
        """Les m états du déroulé latent, depuis le tour coupé avant la valeur de `message`."""
        from chase.llm.latent import latent_rollout
        from scripts.a4_data import sender_tokens
        ids, cut, _ = sender_tokens(self.tokenizer, self.system, self.tools, sender)
        return latent_rollout(self.model, self.inner, ids, cut, m)

    def from_turn(self, sender: dict, m: int):
        """Le message de la campagne : m pas de déroulé, puis les deux liens."""
        return self.from_states(self.rollout(sender, m), m)


# --- mesure 1 : l'entropie croisée ----------------------------------------------

def mismatched(ids: list[str], seed: int = 0) -> dict[str, str]:
    """À chaque exemple, un autre exemple tiré au hasard (permutation sans point fixe)."""
    if len(ids) < 2:  # un exemple seul serait apparié à lui-même : M ne témoignerait de rien
        raise ValueError("le témoin M demande au moins deux exemples")
    order = random.Random(seed).sample(ids, len(ids))
    return {a: order[(k + 1) % len(order)] for k, a in enumerate(order)}


def ce_record(model, encode, filler: int, system: str, tools: list[dict], example: dict,
              messenger: Messenger, states: dict, other: str) -> dict:
    import torch

    from chase.llm.latent import completion_loss, prompt_embeds
    turn_ = example["receiver_turn"]
    out = {"id": example["id"]}

    def loss(user, vectors=None):
        ids, start, target = receiver_tokens(encode, system, tools, user, turn_,
                                             0 if vectors is None else len(vectors), filler)
        slot = None if vectors is None else (start, vectors)
        with torch.no_grad():
            out["tokens"] = len(target)
            return completion_loss(model, prompt_embeds(model, ids, slot), target).item()

    out["T"] = loss(turn_["user_prompt"])
    out["N"] = loss(with_message(turn_["user_prompt"], None))
    latent_user = with_message(turn_["user_prompt"], None, latent=True)
    read = states[example["id"]]
    out["n_states"] = len(read)  # bornés à la valeur : L(m) a parfois moins de m vecteurs
    for m in LENGTHS:
        out[f"L{m}"] = loss(latent_user, messenger.from_states(read, m))
    # un seul déroulé : les k premiers états d'un déroulé de 128 sont ceux d'un déroulé de k
    rolled = messenger.rollout(example["sender"], max(LENGTHS))
    for m in LENGTHS:
        out[f"D{m}"] = loss(latent_user, messenger.from_states(rolled, m))
    out[f"M{GATE_LENGTH}"] = loss(latent_user, messenger.from_states(states[other], GATE_LENGTH))
    return out


def ce_summary(records: list[dict]) -> dict:
    """Entropies croisées par token (pondérées par la longueur des réponses), et R(m)."""
    if not records:
        raise ValueError("aucun exemple d'entropie croisée")
    tokens = sum(r["tokens"] for r in records)
    keys = [k for k in records[0] if k not in ("id", "tokens", "n_states")]
    mean = {k: sum(r[k] * r["tokens"] for r in records) / tokens for k in keys}
    gap = mean["N"] - mean["T"]
    recovered = {k: (mean["N"] - mean[k]) / gap for k in keys if k[0] in "LDM"} if gap else {}
    out = {"examples": len(records), "tokens": tokens, "ce": mean, "recovered": recovered}
    if gap < 0:  # le JSON gêne la réponse du maître au lieu de l'aider : R(m) n'a plus de sens
        out["negative_gap"] = True
    if all("n_states" in r for r in records):
        out["short"] = {m: sum(r["n_states"] < m for r in records) for m in LENGTHS}
    return out


# --- mesure 2 : le comportement -------------------------------------------------

def gate_key(record: dict) -> tuple:
    return record["seed"], record["step"], record["pursuer"], record["condition"]


def replay_record(situation: dict, condition: str, result) -> dict:
    return {"seed": situation["seed"], "step": situation["step"], "pursuer": situation["pursuer"],
            "condition": condition, "move": result.move.name,
            "closer": result.move.name in situation["closer"], "fallback": result.fallback,
            "retries": result.retries, "thinking_tokens": count_tokens(result.thinking),
            "completion_tokens": result.completion_tokens, "latency_ms": result.latency_ms,
            "finish_reason": result.finish_reason, "attempt_errors": result.attempt_errors,
            "thinking": result.thinking, "raw_arguments": result.raw_arguments}


def replay(situations: list[dict], latents: dict, client, system: str, out: str,
           concurrency: int) -> dict:
    """Rejoue, en appels entrelacés, les (situation, condition) absents de `out`."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = _played_keys(path, gate_key)
    todo = [(s, c) for s in situations for c in CONDITIONS
            if (s["seed"], s["step"], s["pursuer"], c) not in done]
    lock = threading.Lock()
    count = {"played": 0, "lost": 0, "completion_tokens": 0}

    def play(item):
        s, c = item
        latent = latents[(s["seed"], s["step"], s["pursuer"])] if c == "L" else None
        result = client.decide_latent(system, user_prompt(s, c), latent)
        with lock:
            if lost(result):
                count["lost"] += 1
                return
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(replay_record(s, c, result), ensure_ascii=False) + "\n")
            count["played"] += 1
            count["completion_tokens"] += result.completion_tokens

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(play, todo))
    return {**count, "wall_s": time.monotonic() - t0}


# --- rapport --------------------------------------------------------------------

def behavior(situations: list[dict], records: list[dict]) -> dict:
    """Coups qui rapprochent et replis par condition, et discordances entre L et N."""
    want = {(s["seed"], s["step"], s["pursuer"], c) for s in situations for c in CONDITIONS}
    got = {gate_key(r): r for r in records}
    if set(got) != want or len(got) != len(records):
        raise SystemExit(f"le rejeu ne couvre pas les situations : {len(want - set(got))} manquantes, "
                         f"{len(records) - len(want & set(got))} en trop ou doublées")
    keys = [(s["seed"], s["step"], s["pursuer"]) for s in situations]
    closer = {c: [got[k + (c,)]["closer"] for k in keys] for c in CONDITIONS}
    return {
        "n": len(keys),
        "closer": {c: sum(v) for c, v in closer.items()},
        "fallbacks": {c: sum(got[k + (c,)]["fallback"] for k in keys) for c in CONDITIONS},
        "thinking": {c: sum(got[k + (c,)]["thinking_tokens"] for k in keys) / len(keys) for c in CONDITIONS},
        "b": sum(l and not n for l, n in zip(closer["L"], closer["N"])),  # L rapproche, pas N
        "c": sum(n and not l for l, n in zip(closer["L"], closer["N"])),
        "a2": sum(s["a2_move"] in s["closer"] for s in situations),
    }


def verdict(b: dict) -> list[tuple[str, str, str, bool]]:
    n, cl, fb = b["n"], b["closer"], b["fallbacks"]
    p = mcnemar_p(b["b"], b["c"])
    cap = max(2 * fb["T"], 1)
    return [
        ("1. L(32) rapproche plus souvent que N", "McNemar exact, p < 0,05",
         f"{_pct(cl['L'], n)} contre {_pct(cl['N'], n)}, p = {_num(f'{p:.3g}')}",
         cl["L"] > cl["N"] and p < 0.05),
        ("2. L(32) à 10 points au plus sous T", f"au moins {_pct1(cl['T'] / n - 0.10)}",
         _pct1(cl["L"] / n), 10 * cl["L"] >= 10 * cl["T"] - n),
        ("3. Replis sous L(32)", f"moins de 5 % des situations et au plus {cap}",
         str(fb["L"]), 20 * fb["L"] < n and fb["L"] <= cap),
    ]


def _num(text: str) -> str:
    return text.replace(".", ",").replace("%", " %")


def _pct1(x: float) -> str:
    return _num(f"{x:.1%}")


def _pct(k: int, n: int) -> str:
    return f"{_pct1(k / n)} ({k} / {n})"


def _seeds(seeds: list[int]) -> str:
    if len(seeds) > 1 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"seeds {seeds[0]} à {seeds[-1]}"
    return f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}"


def _ce_lines(ce: dict) -> list[str]:
    """La mesure 1 : T, N et M dans un tableau, puis L(m) et D(m) côte à côte."""
    where = f" ({_seeds(ce['val_seeds'])})" if ce.get("val_seeds") else ""
    lines = ["", "## Mesure 1 : l'entropie croisée (diagnostic)", "",
             f"{ce['examples']} exemples de validation des données maîtres{where}, {ce['tokens']} "
             "tokens de réponse. Entropie croisée par token de la réponse du maître ; R est la part "
             "de l'écart entre N et T récupérée."]
    if ce.get("negative_gap"):
        lines += ["", "**Attention : l'entropie croisée sous N est plus basse que sous T.** Le JSON "
                  "d'A2 n'aide pas à prédire la réponse du maître : R(m) n'a pas de sens ici."]

    def cell(k):
        if k not in ce["ce"]:
            return "— | —"
        share = ce["recovered"].get(k)
        return f"{_num(f'{ce['ce'][k]:.4f}')} | {'—' if share is None else _pct1(share)}"

    lines += ["", "| Condition | Entropie croisée | R |", "|---|---|---|"]
    lines += [f"| {k} | {cell(k)} |" for k in ce["ce"] if k[0] not in "LD"]
    lengths = sorted({int(k[1:]) for k in ce["ce"] if k[0] in "LD"})
    if lengths:
        short = ce.get("short", {})
        lines += ["", "L(m) : les états lus en teacher forcing, ceux de l'entraînement du lien externe, "
                  "bornés à la valeur du message : un exemple dont la valeur est courte en a moins de "
                  "m. D(m) : le déroulé latent de la campagne, toujours m vecteurs. L'écart entre "
                  "les deux est celui entre l'entraînement et l'inférence.", "",
                  "| m | L(m) : entropie croisée | L(m) : R | D(m) : entropie croisée | D(m) : R "
                  "| Exemples où L(m) a moins de m vecteurs |", "|---|---|---|---|---|---|"]
        lines += [f"| {m} | {cell(f'L{m}')} | {cell(f'D{m}')} | {short.get(m, '—')} |" for m in lengths]
    return lines


def report(situations: list[dict], records: list[dict], ce: dict | None, links_meta: dict,
           fingerprint: str, master_table: str | None = None) -> str:
    b = behavior(situations, records)
    rows = verdict(b)
    ok = all(r[3] for r in rows)
    n = b["n"]
    lines = [
        "# Jalon 3, A4 — porte hors ligne",
        "",
        f"**Verdict : la porte {'est franchie' if ok else 'n’est pas franchie'}.** "
        + ("On lance la campagne m = 32 (plan 3)." if ok else
           "On entraîne un lien dédié à m = 32, sans tirage de longueur, puis on refait le test "
           "(spec A4, § Si la porte échoue)."),
        "",
        f"Liens `{fingerprint}`. Situations : les {n} décisions de la campagne A2 (seeds 0 à 29) où "
        "seul le coéquipier voyait la cible au pas précédent, rejouées sur la pile bf16 sous trois "
        "conditions, en appels entrelacés, avec la validation d'A4.",
        "",
        "## Mesure 2 : le comportement (la règle)",
        "",
        "| | T (JSON d'A2) | N (aucun message) | L(32) |",
        "|---|---|---|---|",
        f"| Coups qui rapprochent de la cible vue | {_pct(b['closer']['T'], n)} | "
        f"{_pct(b['closer']['N'], n)} | {_pct(b['closer']['L'], n)} |",
        f"| Replis | {b['fallbacks']['T']} | {b['fallbacks']['N']} | {b['fallbacks']['L']} |",
        f"| Pensée moyenne (tokens) | {b['thinking']['T']:.0f} | {b['thinking']['N']:.0f} | "
        f"{b['thinking']['L']:.0f} |",
        "",
        f"Dans la campagne A2, ces situations rapprochaient {_pct(b['a2'], n)}. Discordances "
        f"entre L(32) et N : {b['b']} situations où seul L rapproche, {b['c']} où seul N rapproche. "
        "La pensée moyenne porte sur toutes les décisions, replis compris.",
        "",
        "| Critère | Seuil | Mesure | Rempli |",
        "|---|---|---|---|",
    ]
    lines += [f"| {c} | {s} | {m} | {'oui' if r else 'non'} |" for c, s, m, r in rows]
    if ce:
        lines += _ce_lines(ce)
    if links_meta:
        best = links_meta.get("outer", {}).get("best") or {}
        lines += ["", "## Les liens", "",
                  "- Lien interne : distance cosinus de validation (1 − cos) "
                  f"{_num(f'{links_meta['inner']['val_cos_distance']:.4f}')}."
                  if "inner" in links_meta else "- Lien interne : —",
                  f"- Lien externe : meilleure entropie croisée de validation (m = 32) "
                  f"{_num(f'{best.get('val_ce', float('nan')):.4f}')}, après {best.get('examples', '—')} "
                  "exemples." if best else "- Lien externe : —"]
    if master_table:
        lines += ["", "## Les données maîtres, comparées à A2 (non apparié)", "", master_table]
    return "\n".join(lines) + "\n"


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _read_meta(out) -> dict | None:
    path = Path(str(out) + ".meta.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


_LABELS = {"links": "les liens", "concurrency": "la concurrence", "limit": "la limite",
           "val_seeds": "les seeds de validation"}


def _check_meta(path: Path, meta: dict, keys: tuple[str, ...]) -> dict | None:
    """Une reprise se fait dans les conditions de ses passages précédents (comme
    `equivalence.check_same_options`). Rend l'ancienne méta, ou None."""
    old = _read_meta(path)
    if old is None:
        if path.exists() and path.read_text(encoding="utf-8").strip():
            raise SystemExit(f"{path} existe sans sa méta : impossible de vérifier ses conditions")
        return None
    for k in keys:
        if old.get(k) != meta[k]:
            raise SystemExit(f"{path} a été écrit avec {_LABELS[k]} {old.get(k)}, pas {meta[k]} : "
                             "reprendre avec les mêmes, ou écrire dans un autre fichier")
    return old


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--trace", default=A2_TRACE)
    p.add_argument("--out", required=True)
    p = sub.add_parser("ce")
    for name in ("--examples", "--trace", "--cache", "--links", "--out"):
        p.add_argument(name, required=True)
    p.add_argument("--hf-model", default=HF_MODEL_DIR)
    p.add_argument("--limit", type=int, help="essai : les N premiers exemples de validation")
    p = sub.add_parser("replay")
    for name in ("--situations", "--links", "--out"):
        p.add_argument(name, required=True)
    p.add_argument("--trace", default=A2_TRACE)
    p.add_argument("--hf-model", default=HF_MODEL_DIR)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit", type=int, help="essai : les N premières situations")
    p = sub.add_parser("report")
    for name in ("--situations", "--replay", "--links", "--out"):
        p.add_argument(name, required=True)
    p.add_argument("--ce")
    p.add_argument("--master", help="dossier des données maîtres (journal.jsonl, trace)")
    p.add_argument("--a2", default="results/jalon2_a2")
    args = parser.parse_args(argv)

    if args.cmd == "select":
        system, _, records = read_trace(args.trace)
        if system != system_prompt("A2"):
            raise SystemExit("le prompt système d'A2 a changé depuis la campagne")
        situations = select(records)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in situations),
                                  encoding="utf-8")
        a2 = sum(s["a2_move"] in s["closer"] for s in situations)
        print(f"{len(situations)} situations ({a2} rapprochent dans A2) écrites dans {args.out}")
        return 0
    if args.cmd == "ce":
        from tokenizers import Tokenizer

        from chase.llm.latent import load_frozen
        from chase.llm import links as lk
        system, tools, _ = read_trace(args.trace)
        val = [e for e in _jsonl(args.examples) if e["split"] == "val"][:args.limit]
        path = Path(args.out)
        # les entrées d'abord : une reprise incohérente ne doit pas attendre le chargement du modèle
        meta = {"links": lk.fingerprint(args.links), "limit": args.limit,
                "val_seeds": sorted({e["seed"] for e in val})}
        _check_meta(path, meta, ("links", "limit", "val_seeds"))
        path.parent.mkdir(parents=True, exist_ok=True)
        lk.atomic_write_text(Path(args.out + ".meta.json"), json.dumps(meta, indent=2))
        done = _played_keys(path, lambda r: r["id"])  # retire une dernière ligne tronquée
        tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
        model = load_frozen(args.hf_model)
        messenger = Messenger(model, tokenizer, args.links, system, tools)
        states = load_cache(args.cache)
        other = mismatched([e["id"] for e in val])
        encode = lambda t: tokenizer.encode(t, add_special_tokens=False).ids  # noqa: E731
        filler = tokenizer.token_to_id("<pad>")
        for k, e in enumerate(v for v in val if v["id"] not in done):
            record = ce_record(model, encode, filler, system, tools, e, messenger, states, other[e["id"]])
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            if k % 20 == 0:
                print(f"{len(done) + k + 1}/{len(val)} exemples", flush=True)
        print(json.dumps(ce_summary(_jsonl(args.out)), indent=2))
        return 0
    if args.cmd == "replay":
        from chase.llm import links as lk
        from scripts.run_llm import transformers_client
        load_tokenizer()  # avant les threads : truststore modifie ssl pour tout le processus
        system, tools, _ = read_trace(args.trace)
        # l'émetteur est rendu avec ces outils et ce prompt, le récepteur avec ceux d'A2
        # (`decide_latent`) : une autre trace ferait deux tours rendus différemment
        if tools != [move_tool(A2_SPEC)] or system != system_prompt("A2"):
            raise SystemExit(f"{args.trace} : le prompt système ou les outils ne sont pas ceux d'A2")
        situations = _jsonl(args.situations)[:args.limit]
        path = Path(args.out)
        meta = {"links": lk.fingerprint(args.links), "concurrency": args.concurrency,
                "hf_model": args.hf_model}
        old = _check_meta(path, meta, ("links", "concurrency"))
        meta["passes"] = (old or {}).get("passes", [])
        # écrite avant le rejeu : un premier passage tué laisse de quoi vérifier sa reprise
        path.parent.mkdir(parents=True, exist_ok=True)
        lk.atomic_write_text(Path(args.out + ".meta.json"), json.dumps(meta, indent=2))
        client = transformers_client(replace(LLMConfig(), **A2_LLM), args.hf_model, args.concurrency)
        engine = client.engine
        messenger = Messenger(engine.model, engine.tokenizer, args.links, system, tools)
        latents = {(s["seed"], s["step"], s["pursuer"]): messenger.from_turn(s["sender"], GATE_LENGTH)
                   for s in situations}
        run = replay(situations, latents, client, system, args.out, args.concurrency)
        if run["played"] or run["lost"]:  # une reprise sans rien à rejouer n'est pas un passage
            meta["passes"].append(run)
            lk.atomic_write_text(Path(args.out + ".meta.json"), json.dumps(meta, indent=2))
        print(json.dumps(run))
        if run["lost"]:
            print(f"{run['lost']} décisions perdues sur une panne de la pile : relancer la même "
                  "commande, elle les rejouera", file=sys.stderr)
            return 1
        return 0
    from chase.llm import links as lk
    from scripts.a4_data import arm_summary, compare_table
    fingerprint = lk.fingerprint(args.links)
    # le rapport porte sur ces liens : un rejeu ou une mesure faits avec d'autres est refusé
    for name in filter(None, (args.replay, args.ce)):
        meta = _read_meta(name)
        if meta is None or meta.get("links") != fingerprint:
            raise SystemExit(f"{name} a été écrit avec les liens {(meta or {}).get('links')}, "
                             f"pas {fingerprint}")
    links_meta_path = Path(args.links) / "links.json"
    links_meta = json.loads(links_meta_path.read_text(encoding="utf-8")) if links_meta_path.exists() else {}
    ce = None
    if args.ce:
        ce = {**ce_summary(_jsonl(args.ce)), "val_seeds": _read_meta(args.ce)["val_seeds"]}
    master = compare_table(arm_summary(args.a2), arm_summary(args.master)) if args.master else None
    text = report(_jsonl(args.situations), _jsonl(args.replay), ce, links_meta, fingerprint, master)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
