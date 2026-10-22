"""Test d'équivalence de pile (jalon 3, A4, sous-projet 1) : la pile transformers bf16
joue-t-elle comme LM Studio Q6_K ? Spec : docs/superpowers/specs/2026-10-15-jalon3-a4-design.md,
§ Le test d'équivalence.

    python -m scripts.equivalence check-template
    python -m scripts.equivalence select --out results/jalon3_a4_equivalence/situations.jsonl
    python -m scripts.equivalence replay --situations S --out O --backend lmstudio \\
        --base-url http://127.0.0.1:1234/v1 --concurrency 8
    python -m scripts.equivalence replay --situations S --out O --backend transformers \\
        --concurrency 8 [--limit 48]
    python -m scripts.equivalence report --situations S --q6k Q --bf16 B [--probe P] \\
        --out results/jalon3_a4_equivalence.md

`check-template` vérifie, avec le vrai tokenizer, que le gabarit embarqué redonne les
prompt_tokens comptés par LM Studio dans les traces. `select` tire les situations des
traces d'A2 (seeds 0 à 29). `report` applique la règle fixée d'avance et écrit le rapport.

`replay` rejoue les situations sur une pile, une ligne par décision au fil de l'eau, et
reprend un fichier interrompu. Une décision perdue sur une panne de la pile (serveur
injoignable, délai dépassé, erreur CUDA) n'est pas écrite : la commande sort en erreur, et
la relancer la rejoue. Seuls les échecs du modèle sont des replis. Chaque passage s'ajoute
à la méta (`OUT.meta.json`) ; un passage qui n'a rien à rejouer ne la touche pas.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from chase.llm.client import LLMCallResult, LLMClient, LMStudioClient
from chase.llm.config import LLMConfig
from chase.llm.gemma_format import TEMPLATE_SHA256, render_prompt
from chase.llm.message import count_tokens, load_tokenizer
from chase.llm.prompts import MESSAGE_SPECS, system_prompt

A2_TRACE = "results/jalon2_a2/trace"
VISIBLE, HIDDEN = "cible visible", "cible non visible"
QUOTAS = {VISIBLE: 60, HIDDEN: 140}
NO_CALL = "réponse sans appel d'outil valide"
# appel mal formé refusé par LM Studio (HTTP 400) : la même sortie, côté bf16, donne NO_CALL
PEG = "does not match the expected peg-gemma4 format"
# échecs du modèle ; toute autre erreur de tentative est une panne de la pile
MODEL_ERRORS = (NO_CALL, "message invalide", "réponse illisible")
# options de la campagne A2 (results/jalon2_a2.md)
A2_LLM = dict(max_tokens=5600, timeout_s=900.0)


# --- traces ---------------------------------------------------------------------

def read_trace(trace_dir: str) -> tuple[str, list[dict], list[dict]]:
    """(prompt système, outils, décisions) d'un dossier de trace de run_llm --trace."""
    d = Path(trace_dir)
    system = (d / "system_prompt.txt").read_text(encoding="utf-8")
    tools = json.loads((d / "tools.json").read_text(encoding="utf-8"))
    records = []
    for path in sorted(d.glob("seed_*.jsonl")):
        records += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return system, tools, records


def check_template(trace_dir: str) -> tuple[int, list[tuple]]:
    """(décisions comparées, écarts). Un écart : (seed, pas, poursuivant, rendu, LM Studio)."""
    system, tools, records = read_trace(trace_dir)
    tokenizer = load_tokenizer()
    compared, gaps = 0, []
    for r in records:
        if r["fallback"] or not r["prompt_tokens"]:  # un repli n'a pas d'usage
            continue
        n = len(tokenizer.encode(render_prompt(system, r["user_prompt"], tools),
                                 add_special_tokens=False).ids)
        compared += 1
        if n != r["prompt_tokens"]:
            gaps.append((r["seed"], r["step"], r["pursuer"], n, r["prompt_tokens"]))
    return compared, gaps


def stratum(record: dict) -> str:
    """La deuxième ligne de la perception dit si la cible est visible."""
    return HIDDEN if record["perception"].split("\n")[1].startswith("Cible non visible") else VISIBLE


def select(records: list[dict], quotas: dict[str, int] = QUOTAS, seed: int = 0) -> list[dict]:
    """Décisions sans repli, tirées au hasard dans chaque strate, dans l'ordre des seeds."""
    rng = random.Random(seed)
    chosen = []
    for name, n in quotas.items():
        pool = [r for r in records if not r["fallback"] and stratum(r) == name]
        chosen += rng.sample(pool, n)
    chosen.sort(key=lambda r: (r["seed"], r["step"], r["pursuer"]))
    return [{"seed": r["seed"], "step": r["step"], "pursuer": r["pursuer"], "stratum": stratum(r),
             "user_prompt": r["user_prompt"], "trace_move": r["move"],
             "trace_thinking_tokens": r["thinking_tokens"]} for r in chosen]


def sample(situations: list[dict], n: int) -> list[dict]:
    """N situations tirées au hasard (graine 1), dans l'ordre des seeds : un échantillon
    représentatif, là où les premières seeds pensent moins que la moyenne."""
    return sorted(random.Random(1).sample(situations, n), key=key)


# --- rejeu ----------------------------------------------------------------------

def key(record: dict) -> tuple[int, int, int]:
    return record["seed"], record["step"], record["pursuer"]


def model_error(error: str) -> bool:
    return error.startswith(MODEL_ERRORS) or PEG in error


def lost(result: LLMCallResult) -> bool:
    """Repli dû à une panne de la pile, pas au modèle : la décision est à rejouer."""
    return result.fallback and not all(model_error(e) for e in result.attempt_errors)


def replay_record(situation: dict, result: LLMCallResult) -> dict:
    record = {"seed": situation["seed"], "step": situation["step"], "pursuer": situation["pursuer"],
              "stratum": situation["stratum"], "trace_move": situation["trace_move"],
              "move": result.move.name, "fallback": result.fallback, "retries": result.retries,
              "thinking_tokens": count_tokens(result.thinking),
              "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
              "latency_ms": result.latency_ms, "finish_reason": result.finish_reason,
              "attempt_errors": result.attempt_errors,
              # la réponse elle-même, pour analyser un écart sans relouer le pod
              "thinking": result.thinking, "raw_arguments": result.raw_arguments}
    if result.completion_ids:
        record["completion_ids"] = result.completion_ids
    return record


def _played_keys(path: Path, key_of=key) -> set[tuple]:
    """Clés déjà rejouées. Une dernière ligne tronquée (processus tué pendant l'écriture)
    est retirée du fichier ; une ligne illisible ailleurs est une erreur."""
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").split("\n")
    done = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            done.add(key_of(json.loads(line)))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            path.write_text("".join(l + "\n" for l in lines[:i] if l.strip()), encoding="utf-8")
    return done


def replay(situations: list[dict], client: LLMClient, out: str, concurrency: int,
           arm: str = "A2") -> dict:
    """Rejoue les situations absentes de `out`. Rend la mesure de ce passage : décisions
    écrites, décisions perdues sur une panne, durée et tokens des réponses retenues."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = _played_keys(path)
    todo = [s for s in situations if key(s) not in done]
    system, spec = system_prompt(arm), MESSAGE_SPECS.get(arm)
    lock = threading.Lock()
    count = {"played": 0, "lost": 0, "completion_tokens": 0}

    def play(situation: dict):
        result = client.decide(system, situation["user_prompt"], message_spec=spec)
        with lock:
            if lost(result):
                count["lost"] += 1
                return
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(replay_record(situation, result), ensure_ascii=False) + "\n")
            count["played"] += 1
            count["completion_tokens"] += result.completion_tokens

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(play, todo))
    return {**count, "wall_s": time.monotonic() - t0}


def check_same_options(meta: dict | None, backend: str, concurrency: int):
    """Un rejeu se reprend avec la pile et la concurrence de ses passages précédents."""
    if meta is not None and (meta["backend"], meta["concurrency"]) != (backend, concurrency):
        raise SystemExit(f"ce fichier a été rejoué avec {meta['backend']}, concurrence "
                         f"{meta['concurrency']} : reprendre avec les mêmes options")


def merge_meta(meta: dict | None, run: dict, backend: str, concurrency: int) -> dict:
    """Ajoute un passage à la méta d'un rejeu. Le débit porte sur tous les passages : un
    rejeu repris garde la mesure de ses passages précédents."""
    check_same_options(meta, backend, concurrency)
    if meta is None:
        meta = {"backend": backend, "concurrency": concurrency, "template": TEMPLATE_SHA256[:16],
                "passes": []}
    passes = meta["passes"] + [run]
    wall = sum(p["wall_s"] for p in passes)
    tokens = sum(p["completion_tokens"] for p in passes)
    gpu = [p["peak_gpu_gb"] for p in passes if p.get("peak_gpu_gb") is not None]
    reserved = [p["reserved_gpu_gb"] for p in passes if p.get("reserved_gpu_gb") is not None]
    return {**meta, "passes": passes, "played": sum(p["played"] for p in passes),
            "wall_s": wall, "completion_tokens": tokens,
            "tokens_per_s": tokens / wall if wall else 0.0,
            "peak_gpu_gb": max(gpu) if gpu else None,
            "reserved_gpu_gb": max(reserved) if reserved else None}


def make_client(backend: str, base_url: str | None, hf_model: str, batch: int) -> LLMClient:
    cfg = replace(LLMConfig(), **A2_LLM)
    if backend == "lmstudio":
        return LMStudioClient(replace(cfg, base_url=base_url) if base_url else cfg)
    from scripts.run_llm import transformers_client
    return transformers_client(cfg, hf_model, batch)


def _gpu_memory_gb() -> tuple[float | None, float | None]:
    """(pointe allouée, pointe réservée) par ce processus, en Gio. La réservée dit si un
    lot tient dans la carte ; LM Studio tourne dans un autre processus."""
    try:
        import torch
    except ImportError:
        return None, None
    if not torch.cuda.is_available():
        return None, None
    return torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30


# --- rapport --------------------------------------------------------------------

def check_coverage(name: str, records: list[dict], situations: list[dict]):
    """Un rejeu doit couvrir chaque situation une fois : un fichier partiel ou doublé
    fausserait les critères, qui comparent des comptes."""
    got, want = Counter(key(r) for r in records), Counter(key(s) for s in situations)
    if got != want:
        missing, extra = sum((want - got).values()), sum((got - want).values())
        raise SystemExit(f"le rejeu {name} ne couvre pas les situations : {missing} manquantes, "
                         f"{extra} en trop ou doublées")


def summarize(records: list[dict], keys: set | None = None) -> dict:
    """Agrégats d'un rejeu. La pensée est moyennée sur les décisions sans repli, et
    seulement sur `keys` si on la donne : les situations où aucune pile ne s'est repliée."""
    played = [r for r in records if not r["fallback"]]
    thought = [r for r in played if keys is None or key(r) in keys]
    attempts = sum(r["retries"] + 1 for r in records)
    unreadable = sum(e.startswith(NO_CALL) or PEG in e for r in records for e in r["attempt_errors"])
    by = {name: [r for r in records if r["stratum"] == name] for name in QUOTAS}
    return {
        "n": len(records),
        "agree": sum(r["move"] == r["trace_move"] for r in records),
        "agree_by": {k: (sum(r["move"] == r["trace_move"] for r in v), len(v)) for k, v in by.items()},
        "thinking": sum(r["thinking_tokens"] for r in thought) / len(thought) if thought else 0.0,
        "fallbacks": len(records) - len(played),
        "retried": sum(r["retries"] > 0 for r in records),
        "calls_read": 1 - unreadable / attempts if attempts else 0.0,
        "latency_s": sum(r["latency_ms"] for r in played) / len(played) / 1000 if played else 0.0,
    }


def verdict(q6k: dict, bf16: dict) -> list[tuple[str, str, str, bool]]:
    """La règle fixée d'avance : (critère, seuil, mesure, rempli)."""
    a_q, a_b = q6k["agree"] / q6k["n"], bf16["agree"] / bf16["n"]
    # a_b >= a_q - 5 points, en entiers : un écart d'exactement 5 points est accepté
    close = 20 * bf16["agree"] * q6k["n"] >= 20 * q6k["agree"] * bf16["n"] - q6k["n"] * bf16["n"]
    ratio = bf16["thinking"] / q6k["thinking"] if q6k["thinking"] else float("inf")
    # « le double » d'aucun repli serait aucun repli : un repli isolé est toléré
    cap = max(2 * q6k["fallbacks"], 1)
    return [
        ("1. Accord avec le coup de la trace", f"au plus 5 points sous Q6_K ({_pct1(a_q)})",
         _pct1(a_b), close),
        ("2. Pensée moyenne, mêmes situations", "à ± 15 % de Q6_K", _num(f"{ratio - 1:+.1%}"),
         abs(ratio - 1) <= 0.15),
        ("3. Replis", f"au plus {cap}", str(bf16["fallbacks"]), bf16["fallbacks"] <= cap),
    ]


def compare(q6k: list[dict], bf16: list[dict]) -> tuple[dict, dict, list, set]:
    """Agrégats des deux rejeux, pensée sur les situations sans repli des deux côtés,
    et verdict. Rend aussi ces situations communes."""
    common = ({key(r) for r in q6k if not r["fallback"]}
              & {key(r) for r in bf16 if not r["fallback"]})
    sq, sb = summarize(q6k, common), summarize(bf16, common)
    return sq, sb, verdict(sq, sb), common


def _num(text: str) -> str:
    """Notation française : virgule décimale, espace avant %."""
    return text.replace(".", ",").replace("%", " %")


def _pct1(x: float) -> str:
    return _num(f"{x:.1%}")


def _pct(k: int, n: int) -> str:
    return f"{_pct1(k / n)} ({k} / {n})" if n else "—"


def _gb(x: float | None) -> str:
    return _num(f"{x:.1f}") + " Go" if x else "—"


def report(situations: list[dict], q6k: list[dict], bf16: list[dict], q6k_meta: dict,
           bf16_meta: dict, probe_meta: dict | None = None) -> str:
    check_coverage("Q6_K", q6k, situations)
    check_coverage("bf16", bf16, situations)
    sq, sb, rows, common = compare(q6k, bf16)
    ok = all(r[3] for r in rows)
    trace = [s["trace_thinking_tokens"] for s in situations if key(s) in common]
    by_key = {key(r): r["move"] for r in q6k if not r["fallback"]}
    both = [r for r in bf16 if not r["fallback"] and key(r) in by_key]
    direct = sum(r["move"] == by_key[key(r)] for r in both)
    templates = {q6k_meta.get("template"), bf16_meta.get("template")} - {None}
    lines = [
        "# Jalon 3, A4 — test d'équivalence de pile : Q6_K contre bf16",
        "",
        f"**Verdict : la pile bf16 {'est' if ok else 'n’est pas'} équivalente à la pile Q6_K.**"
        + ("" if ok else " On joue la campagne témoin A2 en bf16 avant d'aller plus loin (spec A4)."),
        "",
        f"Situations : {len(situations)} décisions de la campagne A2 (seeds 0 à 29, hors replis de "
        f"la trace), {QUOTAS[VISIBLE]} avec la cible visible et {QUOTAS[HIDDEN]} sans, tirées au "
        "hasard par `scripts/equivalence.py select` (graine 0). Chacune est rejouée avec son prompt "
        "système et son prompt utilisateur exacts, message texte compris, avec les options de la "
        f"campagne A2 (`max_tokens` 5 600, 2 relances). Gabarit `{', '.join(sorted(templates))}`"
        + (" : **les deux rejeux n'ont pas le même gabarit**." if len(templates) > 1 else "."),
        "",
        "| | Q6_K (LM Studio) | bf16 (transformers) |",
        "|---|---|---|",
        f"| Accord avec le coup de la trace | {_pct(sq['agree'], sq['n'])} | {_pct(sb['agree'], sb['n'])} |",
    ]
    for name in QUOTAS:
        lines.append(f"| … {name} | {_pct(*sq['agree_by'][name])} | {_pct(*sb['agree_by'][name])} |")
    lines += [
        f"| Pensée moyenne, situations sans repli des deux côtés ({len(common)}) (tokens) | "
        f"{sq['thinking']:.0f} | {sb['thinking']:.0f} |",
        f"| … même mesure dans la trace d'A2 | {sum(trace) / len(trace):.0f} | |" if trace else
        "| … même mesure dans la trace d'A2 | — | |",
        f"| Replis | {sq['fallbacks']} | {sb['fallbacks']} |",
        f"| Décisions relancées | {sq['retried']} | {sb['retried']} |",
        f"| Appels d'outil lisibles, par tentative | {_pct1(sq['calls_read'])} | {_pct1(sb['calls_read'])} |",
        f"| Latence moyenne | {sq['latency_s']:.0f} s | {sb['latency_s']:.0f} s |",
        f"| Débit total, réponses retenues (tokens/s) | {q6k_meta['tokens_per_s']:.0f}, à "
        f"{q6k_meta['concurrency']} en parallèle | {bf16_meta['tokens_per_s']:.0f}, par lots de "
        f"{bf16_meta['concurrency']} |",
        f"| Mémoire GPU de pointe, allouée / réservée | — | {_gb(bf16_meta.get('peak_gpu_gb'))} / "
        f"{_gb(bf16_meta.get('reserved_gpu_gb'))} |",
        "",
        f"Accord direct entre les deux rejeux, hors replis : {_pct(direct, len(both))}.",
    ]
    if probe_meta:
        lines += ["", f"Sonde par lots de {probe_meta['concurrency']} : {probe_meta['played']} "
                      f"situations tirées au hasard, {probe_meta['tokens_per_s']:.0f} tokens/s, mémoire "
                      f"de pointe {_gb(probe_meta.get('peak_gpu_gb'))} allouée, "
                      f"{_gb(probe_meta.get('reserved_gpu_gb'))} réservée."]
    lines += ["", "## La règle, fixée d'avance", "", "| Critère | Seuil | Mesure | Rempli |",
              "|---|---|---|---|"]
    lines += [f"| {c} | {s} | {m} | {'oui' if r else 'non'} |" for c, s, m, r in rows]
    return "\n".join(lines) + "\n"


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _meta(path: str) -> dict:
    return json.loads(Path(path + ".meta.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-template")
    p.add_argument("--trace", nargs="+", default=[A2_TRACE, "results/jalon2_a1bis/trace",
                                                  "results/jalon2_a3/trace"])
    p = sub.add_parser("select")
    p.add_argument("--trace", default=A2_TRACE)
    p.add_argument("--out", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--situations", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", choices=("lmstudio", "transformers"), required=True)
    p.add_argument("--base-url")
    p.add_argument("--hf-model", default="/workspace/models/gemma-4-12B-it")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, help="N situations tirées au hasard (graine 1) : sonde")
    p = sub.add_parser("report")
    for name in ("--situations", "--q6k", "--bf16", "--out"):
        p.add_argument(name, required=True)
    p.add_argument("--probe")
    args = parser.parse_args(argv)

    if args.cmd == "check-template":
        failed = False
        for trace in args.trace:
            compared, gaps = check_template(trace)
            print(f"{trace} : {compared} décisions, {len(gaps)} écarts" + (f", ex. {gaps[:3]}" if gaps else ""))
            failed |= bool(gaps)
        return 1 if failed else 0
    if args.cmd == "select":
        system, _, records = read_trace(args.trace)
        if system != system_prompt("A2"):
            raise SystemExit("le prompt système d'A2 a changé depuis la campagne")
        chosen = select(records)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in chosen),
                                  encoding="utf-8")
        print(f"{len(chosen)} situations écrites dans {args.out}")
        return 0
    if args.cmd == "replay":
        load_tokenizer()  # avant les threads : truststore modifie ssl pour tout le processus
        situations = _jsonl(args.situations)
        if args.limit:
            situations = sample(situations, args.limit)
        meta_path = Path(args.out + ".meta.json")
        old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        check_same_options(old, args.backend, args.concurrency)  # avant de charger le modèle
        client = make_client(args.backend, args.base_url, args.hf_model, args.concurrency)
        run = replay(situations, client, args.out, args.concurrency)
        if run["played"] or run["lost"]:
            run["peak_gpu_gb"], run["reserved_gpu_gb"] = _gpu_memory_gb()
            meta = merge_meta(old, run, args.backend, args.concurrency)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(run))
        if run["lost"]:
            print(f"{run['lost']} décisions perdues sur une panne de la pile : relancer la même "
                  "commande, elle les rejouera", file=sys.stderr)
            return 1
        return 0
    text = report(_jsonl(args.situations), _jsonl(args.q6k), _jsonl(args.bf16), _meta(args.q6k),
                  _meta(args.bf16), _meta(args.probe) if args.probe else None)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
