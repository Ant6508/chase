"""Entraînement des liens d'A4 (jalon 3, sous-projet 2) sur la pile bf16 : le lien interne,
puis le lien externe. Spec : docs/superpowers/specs/2026-10-15-jalon3-a4-design.md,
§ Le lien interne, § Le lien externe.

    python -m scripts.train_links inner --trace T --out LINKS [--limit N]
    python -m scripts.train_links outer --examples E --trace T --cache C --links LINKS [--limit N]

**Le lien interne.** Sur les tours complets (pensée et appel d'outil) des décisions sans
repli des seeds d'entraînement : cosinus, plus 0,1 de MSE, entre le lien appliqué à l'état
de chaque position et le plongement du token suivant. Une passe, une décision par pas. La
validation porte sur 200 décisions des seeds de validation, tirées à graine fixe. Réentraîner
le lien interne efface le lien externe du dossier : il avait appris sur l'ancien.

**Le lien externe.** Le lien interne est gelé. Pour chaque exemple, `m` est tiré parmi 8,
16, 32, 64 et 128 ; les m premiers états de l'émetteur (cache de `a4_data cache`, qui en
garde moins quand la valeur de `message` est plus courte) passent par les deux liens, et
les vecteurs prennent la place du JSON dans le prompt du récepteur. La perte est l'entropie
croisée de la réponse du maître, pensée et appel d'outil compris, en teacher forcing ; le
gradient traverse le modèle gelé (checkpointing) jusqu'au lien. Deux passes, deux exemples
par pas d'optimisation.

**Le choix du lien.** L'entropie croisée de validation (6 seeds, m = 32) est mesurée tous les
`--eval-every` exemples et à la fin de chaque passe ; une mesure périodique à moins de
`eval_every // 2` exemples d'une fin de passe est sautée, la fin de passe mesurant de toute
façon. Le meilleur lien est gardé dans `outer.pt` ; on s'arrête si deux mesures de suite ne
l'améliorent pas.

**Réglages** : ceux du dépôt RecursiveMAS (AdamW, β = (0,9, 0,95), taux 5e-4, montée sur 10
pas puis décroissance en cosinus, sans décroissance des poids, gradient écrêté à 1). Écarts :
- la MSE du lien interne (0,1, comme le papier) ;
- le nombre de passes du lien externe (2, spec A4) ;
- le lien interne prend une décision par pas, contre 2 séquences dans le dépôt (une décision
  fait environ 2 400 positions).
Un pas qui tombe sur moins de deux exemples (une fin de passe ou une mesure) remet ses
gradients à l'échelle, comme le dépôt.

Le lien externe garde un point de reprise (`outer_checkpoint.pt`) à chaque mesure : la même
commande reprend après une coupure. Le point de reprise note sa configuration (exemples,
passes, graine, longueurs, mesures, lien interne) : une autre configuration est refusée. Le
lien interne (1 à 2 h) se relance depuis le début. Toutes les écritures sont atomiques.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import get_cosine_schedule_with_warmup

from chase.llm import links as lk
from chase.llm.gemma_format import render_prompt
from chase.llm.latent import INNER_MSE_WEIGHT, completion_loss, inner_loss, load_frozen, prompt_embeds
from chase.llm.prompts import with_message
from scripts.a4_data import HF_MODEL_DIR, load_cache, receiver_tokens, split_seeds, turn, turns
from scripts.equivalence import read_trace

LENGTHS = (8, 16, 32, 64, 128)
EVAL_LENGTH = 32
LR, WARMUP, CLIP, BETAS = 5e-4, 10, 1.0, (0.9, 0.95)
OUTER_EPOCHS, OUTER_ACCUM, PATIENCE = 2, 2, 2
INNER_VAL = 200
LOG_EVERY = 50


def _encoder(tokenizer):
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


def _optimizer(params, total_steps: int):
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, betas=BETAS)
    return opt, get_cosine_schedule_with_warmup(opt, WARMUP, max(total_steps, WARMUP + 1))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ids_sha256(examples: list[dict]) -> str:
    return _sha256(json.dumps([e["id"] for e in examples]).encode("utf-8"))


def _write_meta(links_dir: str, key: str, value: dict | None) -> None:
    """Met `value` sous `key` dans links.json ; None retire la clé."""
    path = Path(links_dir) / "links.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if value is None:
        meta.pop(key, None)
    else:
        meta[key] = value
    lk.atomic_write_text(path, json.dumps(meta, indent=2, ensure_ascii=False))


# --- lien interne ---------------------------------------------------------------

def inner_val(decisions: list[dict], n: int = INNER_VAL, seed: int = 0) -> list[dict]:
    """Les décisions de validation du lien interne : n tirées à graine fixe, pas les n
    premières (celles des premiers épisodes de la première seed)."""
    return random.Random(seed).sample(decisions, min(n, len(decisions)))


def train_inner(model, tokenizer, system: str, tools: list[dict], train: list[dict], val: list[dict],
                links_dir: str, seed: int = 0) -> dict:
    encode = _encoder(tokenizer)

    def ids_of(r):
        prompt = encode(render_prompt(system, r["user_prompt"], tools))
        return prompt + encode(turn(r)[0]), len(prompt)

    adapter = lk.Adapter(model.config.hidden_size).to(model.device)
    opt, sched = _optimizer(adapter.parameters(), len(train))
    order = random.Random(seed).sample(train, len(train))
    t0, window = time.monotonic(), []
    for step, r in enumerate(order, 1):
        loss, cos, _ = inner_loss(model, adapter, *ids_of(r))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), CLIP)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        window.append(cos)
        if step % LOG_EVERY == 0 or step == len(order):
            print(f"interne {step}/{len(order)} distance cosinus {sum(window) / len(window):.4f} "
                  f"({time.monotonic() - t0:.0f} s)", flush=True)
            window = []
    adapter.eval()
    with torch.no_grad():
        scores = [inner_loss(model, adapter, *ids_of(r))[1:] for r in val]
    meta = {"steps": len(order), "lr": LR, "betas": list(BETAS), "mse_weight": INNER_MSE_WEIGHT,
            "seed": seed, "val_decisions": len(val),
            "val_cos_distance": sum(c for c, _ in scores) / max(1, len(scores)),
            "val_mse": sum(m for _, m in scores) / max(1, len(scores)),
            "wall_s": time.monotonic() - t0}
    # un nouveau lien interne ne doit jamais se retrouver avec un lien externe appris sur l'ancien
    for name in ("outer.pt", "outer_checkpoint.pt"):
        (Path(links_dir) / name).unlink(missing_ok=True)
    if (Path(links_dir) / "links.json").exists():
        _write_meta(links_dir, "outer", None)
    lk.save_inner(adapter, links_dir)
    _write_meta(links_dir, "inner", meta)
    return meta


# --- lien externe ---------------------------------------------------------------

def example_loss(model, encode, system: str, tools: list[dict], example: dict, states: torch.Tensor,
                 inner, outer, m: int, filler: int) -> tuple[torch.Tensor, int]:
    """(entropie croisée moyenne de la réponse du maître, nombre de tokens), le message
    latent de m positions (moins si le cache en a moins) à la place du JSON."""
    vectors = lk.message(inner, outer, states.to(model.device), m, model.dtype)
    user = with_message(example["receiver_turn"]["user_prompt"], None, latent=True)
    ids, start, target = receiver_tokens(encode, system, tools, user, example["receiver_turn"],
                                         len(vectors), filler)
    return completion_loss(model, prompt_embeds(model, ids, (start, vectors)), target), len(target)


def evaluate(model, encode, system, tools, examples, cache, inner, outer, m: int, filler: int) -> float:
    """Entropie croisée par token, sur tous les tokens des réponses de `examples`."""
    total, tokens = 0.0, 0
    with torch.no_grad():
        for e in examples:
            loss, n = example_loss(model, encode, system, tools, e, cache[e["id"]], inner, outer, m, filler)
            total += loss.item() * n
            tokens += n
    return total / tokens


def plan(train: list[dict], epochs: int, seed: int, lengths=LENGTHS) -> list[tuple[dict, int]]:
    """L'ordre des exemples et la longueur tirée pour chacun, passe par passe : fixés par la
    graine, pour qu'une reprise retrouve exactement la même suite."""
    out = []
    for epoch in range(epochs):
        rng = random.Random(seed * 1000 + epoch)
        out += [(e, rng.choice(lengths)) for e in rng.sample(train, len(train))]
    return out


def eval_points(total: int, ends, eval_every: int) -> set[int]:
    """Les nombres d'exemples après lesquels on mesure : chaque fin de passe, et tous les
    `eval_every` exemples, sauf à moins de `eval_every // 2` d'une fin de passe (elle
    mesure de toute façon : la mesure périodique ne ferait que retarder l'entraînement)."""
    periodic = {d for d in range(eval_every, total + 1, eval_every)
                if all(abs(d - e) >= eval_every // 2 for e in ends)}
    return periodic | set(ends)


def optimizer_steps(total: int, evals: set[int], accum: int = OUTER_ACCUM) -> int:
    """Le nombre exact de pas d'optimisation : un pas tous les `accum` exemples, et un pas à
    chaque mesure, qui remet le compte à zéro (le point de reprise n'a aucun gradient en
    attente)."""
    steps = pending = 0
    for done in range(1, total + 1):
        pending += 1
        if pending == accum or done in evals:
            steps, pending = steps + 1, 0
    return steps


def train_outer(model, tokenizer, system: str, tools: list[dict], train: list[dict], val: list[dict],
                cache: dict, links_dir: str, epochs: int = OUTER_EPOCHS, eval_every: int = 1000,
                seed: int = 0, lengths=LENGTHS) -> dict:
    if eval_every < 1:
        raise ValueError("eval_every doit être strictement positif")
    encode, filler = _encoder(tokenizer), tokenizer.token_to_id("<pad>")
    inner = lk.load_inner(links_dir, model.config.hidden_size, model.device)
    inner_sha = _sha256((Path(links_dir) / "inner" / "adapter.pt").read_bytes())
    outer = lk.CrossModelAdapter(model.config.hidden_size, model.config.hidden_size).to(model.device)
    schedule = plan(train, epochs, seed, lengths)
    ends = [len(train) * (k + 1) for k in range(epochs)]
    evals = eval_points(len(schedule), ends, eval_every)
    total_steps = optimizer_steps(len(schedule), evals)
    opt, sched = _optimizer(outer.parameters(), total_steps)
    config = {"train_examples": len(train), "train_ids_sha256": _ids_sha256(train),
              "val_ids_sha256": _ids_sha256(val), "epochs": epochs, "seed": seed,
              "lengths": list(lengths), "eval_every": eval_every, "inner_sha256": inner_sha,
              "opt_steps": total_steps}
    state = {"done": 0, "best": None, "history": [], "stale": 0, "wall_s": 0.0}
    ckpt = Path(links_dir) / "outer_checkpoint.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        if saved.get("config") != config:
            raise SystemExit(f"{ckpt} : ce point de reprise vient d'une autre configuration "
                             f"({saved.get('config')}, contre {config}) : changer de dossier de liens")
        outer.load_state_dict(saved["outer"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        state = saved["state"]
        del saved  # 74 M de paramètres et l'état d'AdamW : inutile de les garder deux fois
        print(f"reprise après {state['done']} exemples", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    t0, wall0, window, pending = time.monotonic(), state["wall_s"], [], 0
    for k in range(state["done"], len(schedule)):
        if state["stale"] >= PATIENCE:
            break
        example, m = schedule[k]
        model.train()  # le checkpointing ne joue qu'en mode entraînement ; aucun dropout
        loss, _ = example_loss(model, encode, system, tools, example, cache[example["id"]], inner,
                               outer, m, filler)
        (loss / OUTER_ACCUM).backward()
        window.append(loss.item())
        done, pending = k + 1, pending + 1
        # une mesure tombe toujours sur un pas d'optimisation : le point de reprise n'a
        # aucun gradient en attente
        if pending == OUTER_ACCUM or done in evals:
            if pending < OUTER_ACCUM:  # moyenne sur les exemples présents, comme le dépôt
                for p in outer.parameters():
                    if p.grad is not None:
                        p.grad *= OUTER_ACCUM / pending
            torch.nn.utils.clip_grad_norm_(outer.parameters(), CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            pending = 0
        if done % LOG_EVERY == 0:
            print(f"externe {done}/{len(schedule)} entropie croisée {sum(window) / len(window):.4f} "
                  f"({time.monotonic() - t0:.0f} s)", flush=True)
            window = []
        if done in evals:
            model.eval()
            ce = evaluate(model, encode, system, tools, val, cache, inner, outer, EVAL_LENGTH, filler)
            state["history"].append({"examples": done, "val_ce": ce})
            if state["best"] is None or ce < state["best"]["val_ce"]:
                state["best"], state["stale"] = {"examples": done, "val_ce": ce}, 0
                lk.save_outer(outer, links_dir)
            else:
                state["stale"] += 1
            state["done"], state["wall_s"] = done, wall0 + time.monotonic() - t0
            lk.atomic_save({"outer": outer.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "state": state, "config": config}, ckpt)
            print(f"validation à {done} exemples : entropie croisée {ce:.4f} (m = {EVAL_LENGTH}), "
                  f"meilleure {state['best']['val_ce']:.4f}", flush=True)
    model.gradient_checkpointing_disable()
    meta = {"examples_seen": state["done"], "epochs": epochs, "lengths": list(lengths),
            "eval_length": EVAL_LENGTH, "eval_every": eval_every, "patience": PATIENCE,
            "accum": OUTER_ACCUM, "lr": LR, "warmup": WARMUP, "betas": list(BETAS), "seed": seed,
            "train_examples": len(train), "val_examples": len(val), "opt_steps": total_steps,
            "history": state["history"], "best": state["best"],
            "stopped_early": state["done"] < len(schedule), "wall_s": state["wall_s"],
            "inner_sha256": inner_sha, "fingerprint": lk.fingerprint(links_dir)}
    _write_meta(links_dir, "outer", meta)
    return meta


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("doit être strictement positif")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inner")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True, help="dossier des liens")
    p = sub.add_parser("outer")
    p.add_argument("--examples", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--links", required=True)
    p.add_argument("--epochs", type=_positive, default=OUTER_EPOCHS)
    p.add_argument("--eval-every", type=_positive, default=1000)
    for q in sub.choices.values():
        q.add_argument("--hf-model", default=HF_MODEL_DIR)
        q.add_argument("--limit", type=_positive, help="essai : N exemples d'entraînement et de validation")
    args = parser.parse_args(argv)

    # les entrées d'abord : une erreur ne doit pas attendre le chargement des 24 Go du modèle
    from tokenizers import Tokenizer
    system, tools, records = read_trace(args.trace)
    if args.cmd == "inner":
        train_seeds, val_seeds = split_seeds(records)
        train, val = turns(records, train_seeds), inner_val(turns(records, val_seeds))
        if args.limit:
            train, val = train[:args.limit], val[:args.limit]
        if not train or not val:
            raise SystemExit("aucune décision d'entraînement ou de validation")
        tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
        model = load_frozen(args.hf_model)
        print(json.dumps(train_inner(model, tokenizer, system, tools, train, val, args.out), indent=2))
        return 0
    examples = _jsonl(args.examples)
    train = [e for e in examples if e["split"] == "train"]
    val = [e for e in examples if e["split"] == "val"]
    if args.limit:
        train, val = train[:args.limit], val[:args.limit]
    if not train or not val:
        raise SystemExit("aucun exemple d'entraînement ou de validation")
    cache = load_cache(args.cache)
    missing = [e["id"] for e in train + val if e["id"] not in cache]
    if missing:
        raise SystemExit(f"{len(missing)} exemples absents du cache {args.cache} (dont {missing[:3]})")
    if not (Path(args.links) / "inner" / "adapter.pt").exists():
        raise SystemExit(f"pas de lien interne dans {args.links} : lancer d'abord `inner`")
    tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
    model = load_frozen(args.hf_model)
    meta = train_outer(model, tokenizer, system, tools, train, val, cache, args.links,
                       epochs=args.epochs, eval_every=args.eval_every)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
