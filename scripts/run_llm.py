"""Bras A1 (jalon 2) : pilote de mesure puis campagne contre LM Studio (pod RunPod).

    python -m scripts.run_llm --pilot --episodes 1
    python -m scripts.run_llm --pilot --episodes 16 --concurrency 16
    python -m scripts.run_llm --episodes 30 --concurrency 24 --out results/jalon2_a1.md
    python -m scripts.run_llm --pilot --episodes 2 --set max_steps=60 size=15

--concurrency > 1 exécute plusieurs épisodes en parallèle (threads), chacun
avec son propre ChaseEnv (aucun état partagé) — c'est le levier qui exploite
les créneaux concurrents du serveur LM Studio (voir design doc § Exécution
parallèle de la campagne). --concurrency 1 (défaut) reste séquentiel. La
progression par pas (--pilot) n'est affichée qu'en séquentiel : au-delà, les
lignes de plusieurs épisodes s'entrelaceraient sans rien apporter.

--journal écrit chaque épisode dans un fichier JSONL dès qu'il se termine ;
relancer la même commande avec le même journal ne rejoue que les seeds
manquantes (un run tué ne perd que ses épisodes en cours). --base-url vise un
autre serveur que celui de LLMConfig, par ex. http://127.0.0.1:1234/v1 quand
le script tourne sur le pod lui-même (voir scripts/pod/).

--trace DIR écrit, pour le diagnostic, un fichier DIR/seed_<n>.jsonl par
épisode : une ligne par décision (perception envoyée, pensée du modèle, coup,
positions vraies du poursuivant et de la cible), au fil de l'eau.

--arm choisit le bras : A1 (perception de la campagne A1v3, par défaut), A1bis
(lieux nommés, sans communication), A2 (lieux nommés et message JSON au
coéquipier), A2p (A2 et consigne d'usage du message) ou A3 (message minimal :
moi, cible, intention de 3 lieux au plus). Avec --trace, le prompt système du bras
est écrit dans DIR/system_prompt.txt et l'outil dans DIR/tools.json, et chaque
décision garde le prompt utilisateur complet, les messages reçu et émis et les
arguments bruts : le jeu de données d'A4.

--max-tokens N remplace LLMConfig.max_tokens (1600, le budget de la campagne A1v3,
qui reste reproductible sans l'option). Un appel A1bis ou A2 consomme ~2 900 tokens
dont ~2 300 à 3 000 de pensée : ces bras tournent avec le même plafond de 4000,
par ex. --arm A2 --max-tokens 5600. Le budget entre dans les paramètres `llm` du
journal : reprendre un journal avec un autre budget est refusé.

--backend transformers fait tourner gemma-4-12B-it en bf16 dans le processus (jalon 3,
A4 ; requirements-a4.txt, scripts/pod/setup_hf.sh), avec les poids de --hf-model : un
seul moteur pour toutes les parties, qui regroupe leurs appels en lots de --batch
(défaut : --concurrency). Le journal note la pile et l'empreinte du gabarit, et la trace
garde les tokens générés (completion_ids) : les données d'A4 en ont besoin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, replace
from typing import Callable

import numpy as np

from chase.config import ChaseConfig
from chase.env import ChaseEnv, episode_rngs
from chase.llm.client import LLMClient, move_tool
from chase.llm.config import LLMConfig
from chase.llm.gemma_format import TEMPLATE_SHA256
from chase.llm.journal import EpisodeJournal
from chase.llm.logging import EpisodeLLMStats, StepLog
from chase.llm.message import load_tokenizer
from chase.llm.policy import LLMPursuers
from chase.llm.prompts import ARMS, MESSAGE_SPECS, system_prompt
from chase.policies import Percept
from chase.target import ScriptedTarget


BACKENDS = ("lmstudio", "transformers")
HF_MODEL_DIR = "/workspace/models/gemma-4-12B-it"  # scripts/pod/setup_hf.sh


def _percepts(env: ChaseEnv, vis) -> list[Percept]:
    return [Percept(env.pursuer_pos(p), vis[p], env.target_seen_by(vis[p]))
            for p in range(env.cfg.n_pursuers)]


def _trace_record(seed: int, step: int, target: tuple[int, int], log: StepLog) -> dict:
    record = {"seed": seed, "step": step, "pursuer": log.pursuer,
              "pos": [int(v) for v in log.pos], "target": [int(v) for v in target],
              "move": log.move.name, "fallback": log.fallback, "retries": log.retries,
              "prompt_tokens": log.prompt_tokens, "completion_tokens": log.completion_tokens,
              "latency_ms": log.latency_ms, "finish_reason": log.finish_reason,
              "attempt_errors": log.attempt_errors, "perception": log.perception,
              "reasoning": log.reasoning, "thinking": log.thinking,
              # A1bis et A2 : de quoi reconstruire chaque échange (jeu de données d'A4)
              "user_prompt": log.user_prompt, "message_in": log.message_in,
              "message_out": log.message_out, "raw_arguments": log.raw_arguments,
              "message_tokens": log.message_tokens, "thinking_tokens": log.thinking_tokens,
              "unknown_names": log.unknown_names}
    if log.completion_ids:  # pile transformers : le tour exact, pour les données d'A4
        record["completion_ids"] = log.completion_ids
    return record


def prompts_fingerprint(arm: str) -> str:
    """Empreinte du prompt système et de l'outil du bras, inscrite dans les paramètres
    du journal : modifier l'un ou l'autre entre une pause et sa reprise refuse la
    reprise. Elle vaut, pour les campagnes jouées, celle de leur journal."""
    text = system_prompt(arm) + json.dumps(move_tool(MESSAGE_SPECS.get(arm)), sort_keys=True,
                                           ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def run_llm_episode(cfg: ChaseConfig, llm_cfg: LLMConfig, seed: int,
                     on_step: Callable[[ChaseEnv, LLMPursuers], None] | None = None,
                     trace_path: str | None = None, client: LLMClient | None = None,
                     arm: str = "A1"):
    env = ChaseEnv(cfg)
    env.reset(seed=seed)
    rngs = episode_rngs(seed)
    policy = LLMPursuers(cfg, llm_cfg, client=client, arm=arm)
    policy.reset(env.graph, rngs["pursuers"])
    target = ScriptedTarget(env.graph, rngs["target"], cfg.target_memory, cfg.target_cycle_bias)

    t0 = time.monotonic()
    vis = env.visibility()
    policy.update(_percepts(env, vis))
    history = [env.confinement]  # comme chase/runner.py::run_episode
    if on_step:
        on_step(env, policy)
    with open(trace_path, "w", encoding="utf-8") if trace_path else nullcontext() as trace:
        while not env.done:
            step, target_pos = env.step_count, env.target_pos
            moves = policy.act(_percepts(env, vis))
            if trace:
                for log in policy.step_logs[-cfg.n_pursuers:]:
                    trace.write(json.dumps(_trace_record(seed, step, target_pos, log),
                                           ensure_ascii=False) + "\n")
                trace.flush()
            pursuers = [env.pursuer_pos(p) for p in range(cfg.n_pursuers)]
            moves.append(target.act(env.target_pos, vis[env.target_id], pursuers))
            vis = env.step_moves(moves)
            policy.update(_percepts(env, vis))
            history.append(env.confinement)
            if on_step:
                on_step(env, policy)
    # après capture, le confinement reste nul jusqu'à T
    history += [0.0] * (cfg.max_steps + 1 - len(history))
    wall_time_s = time.monotonic() - t0

    stats = EpisodeLLMStats.from_steps(policy.step_logs, wall_time_s)
    return env.captured, env.step_count, env.confinement, stats, float(np.mean(history))


def transformers_client(llm_cfg: LLMConfig, model_dir: str, max_batch: int) -> LLMClient:
    """Le client de --backend transformers. Import tardif : torch n'est pas requis
    pour LM Studio."""
    from chase.llm.hf_client import TransformersClient
    from chase.llm.hf_engine import HFEngine
    return TransformersClient(llm_cfg, HFEngine.load(model_dir, max_batch=max_batch))


def _parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        out[key] = json.loads(value)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], help="surcharges clé=valeur de ChaseConfig")
    parser.add_argument("--pilot", action="store_true",
                        help="affiche le temps par épisode/appel sans écrire de tableau")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="épisodes exécutés en parallèle (threads) ; 1 = séquentiel")
    parser.add_argument("--out", help="écrit le tableau Markdown dans ce fichier")
    parser.add_argument("--journal",
                        help="JSONL : un épisode par ligne dès qu'il se termine ; reprise si existant")
    parser.add_argument("--base-url", help="serveur LM Studio (défaut : LLMConfig.base_url)")
    parser.add_argument("--trace",
                        help="dossier : une trace JSONL pas à pas par seed, pour le diagnostic")
    parser.add_argument("--timeout", type=float,
                        help="délai par appel en secondes (défaut : LLMConfig.timeout_s) ; "
                             "à allonger sur un GPU lent")
    parser.add_argument("--max-tokens", type=int,
                        help="budget de complétion par appel (défaut : LLMConfig.max_tokens, 1600) ; "
                             "A1bis et A2 : 4000")
    parser.add_argument("--arm", choices=ARMS, default="A1",
                        help="A1 : perception A1v3 ; A1bis : lieux nommés ; A2, A2p : lieux et "
                             "message ; A3 : message minimal")
    parser.add_argument("--backend", choices=BACKENDS, default="lmstudio",
                        help="lmstudio : serveur LM Studio (Q6_K) ; transformers : gemma-4-12B-it "
                             "en bf16 dans le processus (jalon 3)")
    parser.add_argument("--hf-model", default=HF_MODEL_DIR,
                        help="dossier des poids de google/gemma-4-12B-it (--backend transformers)")
    parser.add_argument("--batch", type=int,
                        help="taille maximale d'un lot du moteur transformers (défaut : --concurrency)")
    args = parser.parse_args()

    cfg = ChaseConfig().replace(**_parse_overrides(args.set))
    llm_cfg = LLMConfig()
    if args.base_url:
        llm_cfg = replace(llm_cfg, base_url=args.base_url)
    if args.timeout:
        llm_cfg = replace(llm_cfg, timeout_s=args.timeout)
    if args.max_tokens:
        llm_cfg = replace(llm_cfg, max_tokens=args.max_tokens)
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    if args.trace:
        os.makedirs(args.trace, exist_ok=True)
        with open(os.path.join(args.trace, "system_prompt.txt"), "w", encoding="utf-8") as f:
            f.write(system_prompt(args.arm))
        # la partie de l'outil que le prompt de l'émetteur ajoute (A4 la reconstituera)
        with open(os.path.join(args.trace, "tools.json"), "w", encoding="utf-8") as f:
            json.dump([move_tool(MESSAGE_SPECS.get(args.arm))], f, indent=2, ensure_ascii=False)

    journal = None
    done: dict[int, dict] = {}
    if args.journal:
        # l'adresse du serveur n'entre pas dans les paramètres : même modèle en local
        # ou sur le pod, un run peut reprendre de l'un à l'autre
        llm_params = {k: v for k, v in asdict(llm_cfg).items() if k != "base_url"}
        params = {"game": cfg.as_dict(), "llm": llm_params}
        if args.arm != "A1":
            # A1 garde les paramètres des journaux A1v3, qui restent reprenables
            params["arm"] = args.arm
            params["prompts"] = prompts_fingerprint(args.arm)
        if args.backend != "lmstudio":
            # les journaux LM Studio gardent leurs paramètres, et restent reprenables
            params["backend"] = args.backend
            params["template"] = TEMPLATE_SHA256[:16]
        journal = EpisodeJournal(args.journal, params)
        done = {s: r for s, r in journal.completed().items() if s in seeds}
        if done:
            print(f"reprise : {len(done)} épisode(s) déjà dans {args.journal}, "
                  f"{len(seeds) - len(done)} à jouer", flush=True)

    def _play_one(seed: int):
        t0 = time.monotonic()

        on_step = None
        if args.pilot and args.concurrency == 1:
            def on_step(env, policy, t0=t0):
                elapsed = time.monotonic() - t0
                print(f"  pas {env.step_count}/{cfg.max_steps} temps_écoulé={elapsed:.1f}s",
                      flush=True)

        trace_path = os.path.join(args.trace, f"seed_{seed}.jsonl") if args.trace else None
        # sans client partagé, chaque épisode crée son client LM Studio, comme avant
        shared = {"client": client} if client is not None else {}
        captured, steps, confinement, stats, mean_confinement = run_llm_episode(
            cfg, llm_cfg, seed, on_step=on_step, trace_path=trace_path, arm=args.arm, **shared)
        episode_wall_s = time.monotonic() - t0
        if journal:
            journal.append({"seed": seed, "captured": captured, "steps": steps,
                            "confinement": confinement, "mean_confinement": mean_confinement,
                            "wall_time_s": episode_wall_s,
                            "stats": asdict(stats)})
        print(f"seed {seed}: capturé={captured} pas={steps} "
              f"temps={episode_wall_s:.1f}s latence_moy={stats.mean_latency_ms:.0f}ms "
              f"replis={stats.fallback_count} msg_moy={stats.mean_message_tokens:.0f}", flush=True)
        return seed, captured, steps, confinement, mean_confinement, stats, episode_wall_s

    def _run_one(seed: int):
        """Une exception dans un épisode n'arrête pas la campagne : la seed n'est pas
        journalisée (elle sera rejouée à la reprise) et sort sur stderr."""
        try:
            return _play_one(seed)
        except Exception:
            print(f"seed {seed}: ÉCHEC", file=sys.stderr, flush=True)
            traceback.print_exc()
            failed.append(seed)
            return None

    # chargement unique, avant les threads : truststore modifie ssl pour tout le processus
    load_tokenizer()
    # un seul moteur transformers pour toutes les parties : ses lots les réunissent
    client = (transformers_client(llm_cfg, args.hf_model, args.batch or args.concurrency)
              if args.backend == "transformers" else None)

    # journaux anciens : pas de confinement moyen
    rows = [(s, r["captured"], r["steps"], r["confinement"],
             r.get("mean_confinement", float("nan")), EpisodeLLMStats(**r["stats"]),
             r["wall_time_s"]) for s, r in done.items()]
    failed: list[int] = []
    todo = [seed for seed in seeds if seed not in done]
    if args.concurrency <= 1:
        for seed in todo:
            row = _run_one(seed)
            if row:
                rows.append(row)
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(_run_one, seed) for seed in todo]
            for future in as_completed(futures):
                row = future.result()
                if row:
                    rows.append(row)
    # ni l'ordre de complétion ni celui de la reprise ne sont l'ordre des seeds
    rows.sort(key=lambda r: r[0])

    if args.pilot:
        return

    lines = [
        f"Bras {args.arm}. Seeds {args.first_seed}..{args.first_seed + args.episodes - 1} "
        f"({args.episodes} épisodes), T = {cfg.max_steps}.",
        "",
        "| Seed | Capture | Pas | Confinement à T | Confinement moyen | Temps mural (s) | Latence moy. (ms) | Replis "
        "| Positions/message |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for seed, captured, steps, confinement, mean_conf, stats, wall_s in rows:
        lines.append(
            f"| {seed} | {'oui' if captured else 'non'} | {steps} | {confinement:.3f} "
            f"| {mean_conf:.3f} | {wall_s:.1f} | {stats.mean_latency_ms:.0f} | {stats.fallback_count} "
            f"| {stats.mean_message_tokens:.0f} |")
    if failed:
        lines += ["", f"seeds en échec : {', '.join(map(str, sorted(failed)))}"]
    lines += ["", "Paramètres du jeu :", "", "```json", json.dumps(cfg.as_dict(), indent=2), "```"]
    table = "\n".join(lines)
    print(table)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
