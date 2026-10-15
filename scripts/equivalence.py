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
traces d'A2 (seeds 0 à 29). `replay` les rejoue sur une pile, en reprenant un fichier
interrompu ; `report` applique la règle fixée d'avance et écrit le rapport.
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

from chase.llm.client import LLMCallResult, LLMClient, LMStudioClient
from chase.llm.config import LLMConfig
from chase.llm.gemma_format import TEMPLATE_SHA256, render_prompt
from chase.llm.message import count_tokens, load_tokenizer
from chase.llm.prompts import MESSAGE_SPECS, system_prompt

A2_TRACE = "results/jalon2_a2/trace"
VISIBLE, HIDDEN = "cible visible", "cible non visible"
QUOTAS = {VISIBLE: 60, HIDDEN: 140}
NO_CALL = "réponse sans appel d'outil valide"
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


# --- rejeu ----------------------------------------------------------------------

def key(record: dict) -> tuple[int, int, int]:
    return record["seed"], record["step"], record["pursuer"]


def replay_record(situation: dict, result: LLMCallResult) -> dict:
    return {"seed": situation["seed"], "step": situation["step"], "pursuer": situation["pursuer"],
            "stratum": situation["stratum"], "trace_move": situation["trace_move"],
            "move": result.move.name, "fallback": result.fallback, "retries": result.retries,
            "thinking_tokens": count_tokens(result.thinking),
            "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
            "latency_ms": result.latency_ms, "finish_reason": result.finish_reason,
            "attempt_errors": result.attempt_errors}


def replay(situations: list[dict], client: LLMClient, out: str, concurrency: int,
           arm: str = "A2") -> dict:
    """Rejoue les situations absentes de `out` (reprise), une ligne par décision au fil
    de l'eau. Rend la mesure du débit de ce passage."""
    path = Path(out)
    done = {key(json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines()} \
        if path.exists() else set()
    todo = [s for s in situations if key(s) not in done]
    system, spec = system_prompt(arm), MESSAGE_SPECS.get(arm)
    lock = threading.Lock()
    tokens = [0]

    def play(situation: dict):
        result = client.decide(system, situation["user_prompt"], message_spec=spec)
        record = replay_record(situation, result)
        with lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            tokens[0] += result.completion_tokens

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(play, todo))
    wall = time.monotonic() - t0
    return {"played": len(todo), "concurrency": concurrency, "wall_s": wall,
            "completion_tokens": tokens[0], "tokens_per_s": tokens[0] / wall if wall else 0.0}


def make_client(backend: str, base_url: str | None, hf_model: str, batch: int) -> LLMClient:
    cfg = replace(LLMConfig(), **A2_LLM)
    if backend == "lmstudio":
        return LMStudioClient(replace(cfg, base_url=base_url) if base_url else cfg)
    from scripts.run_llm import transformers_client
    return transformers_client(cfg, hf_model, batch)


def _gpu_memory_gb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None


# --- rapport --------------------------------------------------------------------

def summarize(records: list[dict]) -> dict:
    played = [r for r in records if not r["fallback"]]
    attempts = sum(r["retries"] + 1 for r in records)
    no_call = sum(e.startswith(NO_CALL) for r in records for e in r["attempt_errors"])
    by = {name: [r for r in records if r["stratum"] == name] for name in QUOTAS}
    return {
        "n": len(records),
        "agree": sum(r["move"] == r["trace_move"] for r in records),
        "agree_by": {k: (sum(r["move"] == r["trace_move"] for r in v), len(v)) for k, v in by.items()},
        "thinking": sum(r["thinking_tokens"] for r in played) / len(played) if played else 0.0,
        "fallbacks": len(records) - len(played),
        "retried": sum(r["retries"] > 0 for r in records),
        "calls_read": 1 - no_call / attempts if attempts else 0.0,
        "latency_s": sum(r["latency_ms"] for r in played) / len(played) / 1000 if played else 0.0,
    }


def verdict(q6k: dict, bf16: dict) -> list[tuple[str, str, str, bool]]:
    """La règle fixée d'avance : (critère, seuil, mesure, rempli)."""
    a_q, a_b = q6k["agree"] / q6k["n"], bf16["agree"] / bf16["n"]
    ratio = bf16["thinking"] / q6k["thinking"] if q6k["thinking"] else float("inf")
    # « le double » d'aucun repli serait aucun repli : un repli isolé est toléré
    cap = max(2 * q6k["fallbacks"], 1)
    return [
        ("1. Accord avec le coup de la trace", f"au plus 5 points sous Q6_K ({a_q:.1%})",
         f"{a_b:.1%}", a_b >= a_q - 0.05),
        ("2. Pensée moyenne", "à ± 15 % de Q6_K", f"{ratio - 1:+.1%}", abs(ratio - 1) <= 0.15),
        ("3. Replis", f"au plus {cap}", str(bf16["fallbacks"]), bf16["fallbacks"] <= cap),
    ]


def _pct(k: int, n: int) -> str:
    return f"{k / n:.1%} ({k} / {n})" if n else "—"


def report(situations: list[dict], q6k: list[dict], bf16: list[dict], q6k_meta: dict,
           bf16_meta: dict, probe_meta: dict | None = None) -> str:
    sq, sb = summarize(q6k), summarize(bf16)
    rows = verdict(sq, sb)
    ok = all(r[3] for r in rows)
    by_key = {key(r): r["move"] for r in q6k}
    both = [r for r in bf16 if key(r) in by_key]
    direct = sum(r["move"] == by_key[key(r)] for r in both)
    mem = bf16_meta.get("peak_gpu_gb")
    lines = [
        "# Jalon 3, A4 — test d'équivalence de pile : Q6_K contre bf16",
        "",
        f"**Verdict : la pile bf16 {'est' if ok else 'n’est pas'} équivalente à la pile Q6_K.**"
        + ("" if ok else " On joue la campagne témoin A2 en bf16 avant d'aller plus loin (spec A4)."),
        "",
        f"Situations : {len(situations)} décisions de la campagne A2 (seeds 0 à 29), "
        f"{QUOTAS[VISIBLE]} avec la cible visible et {QUOTAS[HIDDEN]} sans, tirées au hasard par "
        "`scripts/equivalence.py select` (graine 0). Chacune est rejouée avec son prompt système et "
        "son prompt utilisateur exacts, message texte compris, avec les options de la campagne A2 "
        f"(`max_tokens` 5 600, 2 relances). Gabarit `{TEMPLATE_SHA256[:16]}`.",
        "",
        "| | Q6_K (LM Studio) | bf16 (transformers) |",
        "|---|---|---|",
        f"| Accord avec le coup de la trace | {_pct(sq['agree'], sq['n'])} | {_pct(sb['agree'], sb['n'])} |",
    ]
    for name in QUOTAS:
        lines.append(f"| … {name} | {_pct(*sq['agree_by'][name])} | {_pct(*sb['agree_by'][name])} |")
    lines += [
        f"| Pensée moyenne, hors replis (tokens) | {sq['thinking']:.0f} | {sb['thinking']:.0f} |",
        f"| Replis | {sq['fallbacks']} | {sb['fallbacks']} |",
        f"| Décisions relancées | {sq['retried']} | {sb['retried']} |",
        f"| Appels d'outil lisibles, par tentative | {sq['calls_read']:.1%} | {sb['calls_read']:.1%} |",
        f"| Latence moyenne | {sq['latency_s']:.0f} s | {sb['latency_s']:.0f} s |",
        f"| Débit total, {q6k_meta['concurrency']} séquences en parallèle | "
        f"{q6k_meta['tokens_per_s']:.0f} tokens/s | {bf16_meta['tokens_per_s']:.0f} tokens/s |",
        f"| Mémoire GPU de pointe | — | {f'{mem:.1f} Go' if mem else '—'} |",
        "",
        f"Accord direct entre les deux rejeux : {_pct(direct, len(both))}.",
    ]
    if probe_meta:
        pm = probe_meta.get("peak_gpu_gb")
        lines += ["", f"Sonde à {probe_meta['concurrency']} séquences par lot : {probe_meta['played']} "
                      f"situations, {probe_meta['tokens_per_s']:.0f} tokens/s"
                      + (f", mémoire de pointe {pm:.1f} Go." if pm else ".")]
    lines += ["", "## La règle, fixée d'avance", "", "| Critère | Seuil | Mesure | Rempli |",
              "|---|---|---|---|"]
    lines += [f"| {c} | {s} | {m} | {'oui' if r else 'non'} |" for c, s, m, r in rows]
    return "\n".join(lines) + "\n"


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]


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
    p.add_argument("--limit", type=int, help="les N premières situations seulement (sonde)")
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
        situations = _jsonl(args.situations)[:args.limit]
        client = make_client(args.backend, args.base_url, args.hf_model, args.concurrency)
        meta = replay(situations, client, args.out, args.concurrency)
        meta.update(backend=args.backend, peak_gpu_gb=_gpu_memory_gb(), template=TEMPLATE_SHA256[:16])
        Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta))
        return 0
    text = report(_jsonl(args.situations), _jsonl(args.q6k), _jsonl(args.bf16), _meta(args.q6k),
                  _meta(args.bf16), _meta(args.probe) if args.probe else None)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
