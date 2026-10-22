"""Entraînement des liens d'A4 (jalon 3, sous-projet 2) sur la pile bf16 : le lien interne,
puis le lien externe. Spec : docs/superpowers/specs/2026-10-15-jalon3-a4-design.md,
§ Le lien interne, § Le lien externe.

    python -m scripts.train_links inner --trace T --out LINKS [--limit N]
    python -m scripts.train_links outer --examples E --trace T --cache C --links LINKS [--limit N]

**Le lien interne.** Sur les tours complets (pensée et appel d'outil) des décisions sans
repli des seeds d'entraînement : cosinus, plus 0,1 de MSE, entre le lien appliqué à l'état
de chaque position et le plongement du token suivant. Une passe, une décision par pas.

**Le lien externe.** Le lien interne est gelé. Pour chaque exemple, `m` est tiré parmi 8,
16, 32, 64 et 128 ; les m premiers états de l'émetteur (cache de `a4_data cache`) passent
par les deux liens, et les vecteurs prennent la place du JSON dans le prompt du récepteur.
La perte est l'entropie croisée de la réponse du maître, pensée et appel d'outil compris,
en teacher forcing ; le gradient traverse le modèle gelé (checkpointing) jusqu'au lien.
Deux passes, deux exemples par pas d'optimisation.

**Le choix du lien.** L'entropie croisée de validation (6 seeds, m = 32) est mesurée tous les
`--eval-every` exemples et à la fin de chaque passe. Le meilleur lien est gardé dans
`outer.pt` ; on s'arrête si deux mesures de suite ne l'améliorent pas.

**Réglages** : ceux du dépôt RecursiveMAS (AdamW, taux 5e-4, montée sur 10 pas puis
décroissance en cosinus, sans décroissance des poids, gradient écrêté à 1), sauf la MSE du
lien interne (0,1, comme le papier) et le nombre de passes du lien externe (2, spec A4).

Le lien externe garde un point de reprise (`outer_checkpoint.pt`) à chaque mesure : la même
commande reprend après une coupure. Le lien interne (1 à 2 h) se relance depuis le début.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import get_cosine_schedule_with_warmup

from chase.llm import links as lk
from chase.llm.gemma_format import render_prompt
from chase.llm.latent import completion_loss, inner_loss, load_frozen, prompt_embeds
from chase.llm.prompts import with_message
from scripts.a4_data import HF_MODEL_DIR, load_cache, receiver_tokens, split_seeds, turn, turns
from scripts.equivalence import read_trace

LENGTHS = (8, 16, 32, 64, 128)
EVAL_LENGTH = 32
LR, WARMUP, CLIP = 5e-4, 10, 1.0
OUTER_EPOCHS, OUTER_ACCUM, PATIENCE = 2, 2, 2
LOG_EVERY = 50


def _encoder(tokenizer):
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


def _optimizer(params, total_steps: int):
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    return opt, get_cosine_schedule_with_warmup(opt, WARMUP, max(total_steps, WARMUP + 1))


def _write_meta(links_dir: str, key: str, value: dict) -> None:
    path = Path(links_dir) / "links.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    meta[key] = value
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


# --- lien interne ---------------------------------------------------------------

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
            print(f"interne {step}/{len(order)} cosinus {sum(window) / len(window):.4f} "
                  f"({time.monotonic() - t0:.0f} s)", flush=True)
            window = []
    adapter.eval()
    with torch.no_grad():
        scores = [inner_loss(model, adapter, *ids_of(r))[1:] for r in val]
    meta = {"steps": len(order), "lr": LR, "mse_weight": 0.1, "seed": seed,
            "val_decisions": len(val), "val_cosine": sum(c for c, _ in scores) / max(1, len(scores)),
            "val_mse": sum(m for _, m in scores) / max(1, len(scores)),
            "wall_s": time.monotonic() - t0}
    lk.save_inner(adapter, links_dir)
    _write_meta(links_dir, "inner", meta)
    return meta


# --- lien externe ---------------------------------------------------------------

def example_loss(model, encode, system: str, tools: list[dict], example: dict, states: torch.Tensor,
                 inner, outer, m: int, filler: int) -> tuple[torch.Tensor, int]:
    """(entropie croisée moyenne de la réponse du maître, nombre de tokens), le message
    latent de m positions à la place du JSON."""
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


def train_outer(model, tokenizer, system: str, tools: list[dict], train: list[dict], val: list[dict],
                cache: dict, links_dir: str, epochs: int = OUTER_EPOCHS, eval_every: int = 1000,
                seed: int = 0, lengths=LENGTHS) -> dict:
    encode, filler = _encoder(tokenizer), tokenizer.token_to_id("<pad>")
    inner = lk.load_inner(links_dir, model.config.hidden_size, model.device)
    outer = lk.CrossModelAdapter(model.config.hidden_size, model.config.hidden_size).to(model.device)
    schedule = plan(train, epochs, seed, lengths)
    opt, sched = _optimizer(outer.parameters(), -(-len(schedule) // OUTER_ACCUM))
    state = {"done": 0, "best": None, "history": [], "stale": 0}
    ckpt = Path(links_dir) / "outer_checkpoint.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        outer.load_state_dict(saved["outer"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        state = saved["state"]
        print(f"reprise après {state['done']} exemples", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    t0, window = time.monotonic(), []
    ends = {len(train) * (k + 1) for k in range(epochs)}
    for k in range(state["done"], len(schedule)):
        if state["stale"] >= PATIENCE:
            break
        example, m = schedule[k]
        model.train()  # le checkpointing ne joue qu'en mode entraînement ; aucun dropout
        loss, _ = example_loss(model, encode, system, tools, example, cache[example["id"]], inner,
                               outer, m, filler)
        (loss / OUTER_ACCUM).backward()
        window.append(loss.item())
        done = k + 1
        # une mesure tombe toujours sur un pas d'optimisation : le point de reprise n'a
        # aucun gradient en attente
        boundary = done % eval_every == 0 or done in ends or done == len(schedule)
        if done % OUTER_ACCUM == 0 or boundary:
            torch.nn.utils.clip_grad_norm_(outer.parameters(), CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if done % LOG_EVERY == 0:
            print(f"externe {done}/{len(schedule)} entropie croisée {sum(window) / len(window):.4f} "
                  f"({time.monotonic() - t0:.0f} s)", flush=True)
            window = []
        if boundary:
            model.eval()
            ce = evaluate(model, encode, system, tools, val, cache, inner, outer, EVAL_LENGTH, filler)
            state["history"].append({"examples": done, "val_ce": ce})
            if state["best"] is None or ce < state["best"]["val_ce"]:
                state["best"], state["stale"] = {"examples": done, "val_ce": ce}, 0
                lk.save_outer(outer, links_dir)
            else:
                state["stale"] += 1
            state["done"] = done
            torch.save({"outer": outer.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "state": state}, ckpt)
            print(f"validation à {done} exemples : entropie croisée {ce:.4f} (m = {EVAL_LENGTH}), "
                  f"meilleure {state['best']['val_ce']:.4f}", flush=True)
    model.gradient_checkpointing_disable()
    meta = {"examples_seen": state["done"], "epochs": epochs, "lengths": list(lengths),
            "eval_length": EVAL_LENGTH, "accum": OUTER_ACCUM, "lr": LR, "seed": seed,
            "train_examples": len(train), "val_examples": len(val),
            "history": state["history"], "best": state["best"],
            "stopped_early": state["stale"] >= PATIENCE, "fingerprint": lk.fingerprint(links_dir)}
    _write_meta(links_dir, "outer", meta)
    return meta


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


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
    p.add_argument("--epochs", type=int, default=OUTER_EPOCHS)
    p.add_argument("--eval-every", type=int, default=1000)
    for q in sub.choices.values():
        q.add_argument("--hf-model", default=HF_MODEL_DIR)
        q.add_argument("--limit", type=int, help="essai : N exemples d'entraînement et de validation")
    args = parser.parse_args(argv)

    from tokenizers import Tokenizer
    system, tools, records = read_trace(args.trace)
    tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
    model = load_frozen(args.hf_model)
    if args.cmd == "inner":
        train_seeds, val_seeds = split_seeds(records)
        train, val = turns(records, train_seeds), turns(records, val_seeds)[:200]
        if args.limit:
            train, val = train[:args.limit], val[:args.limit]
        print(json.dumps(train_inner(model, tokenizer, system, tools, train, val, args.out), indent=2))
        return 0
    examples = _jsonl(args.examples)
    train = [e for e in examples if e["split"] == "train"]
    val = [e for e in examples if e["split"] == "val"]
    if args.limit:
        train, val = train[:args.limit], val[:args.limit]
    meta = train_outer(model, tokenizer, system, tools, train, val, load_cache(args.cache), args.links,
                       epochs=args.epochs, eval_every=args.eval_every)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
