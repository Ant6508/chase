"""Calculs du canal latent d'A4 sur le modèle gelé (jalon 3, sous-projet 2) : états de
l'émetteur, vecteurs d'entrée du récepteur, perte du récepteur, perte du lien interne.
Spec : docs/superpowers/specs/2026-10-15-jalon3-a4-design.md, § Sous-projet 2.

`model` est la partie texte de gemma-4-12B-it (`hf_engine.load_text_model`). Les états
sont ceux de dernière couche, après la normalisation finale : `model.model(...)
.last_hidden_state`, égal à `hidden_states[-1]`, sans calculer les logits.

**Les positions des états de l'émetteur.** Le tour de l'émetteur est coupé juste avant le
premier token de la valeur de `message` (indice `cut`). Ce token est `:{` : le tokenizer de
gemma-4 réunit les deux-points de la clé et l'accolade de la valeur, et le préfixe finit sur
`message`. Quand le modèle écrit le message comme une chaîne JSON (106 tours sur 2 536 dans
A2), la valeur commence par le guillemet natif `<|"|>`, et le préfixe finit sur `:`. Au
déroulé (plan 3), le premier état est celui de la dernière position du préfixe (`cut - 1`),
et chaque état suivant vient d'une entrée que le lien interne a faite à partir
du précédent. En teacher forcing, on prend donc les états des positions `cut - 1` à
`cut + n - 2` : le premier est exactement celui du déroulé, et le k-ième est celui que le
déroulé approche. À l'entraînement et pour la mesure en teacher forcing, la plage s'arrête
à la fin de la valeur (`a4_data.sender_tokens`) ; le déroulé, lui, fait toujours m pas. Le
dépôt RecursiveMAS prend, lui, les états des tokens de la réponse, décalés d'une position
par rapport à son propre déroulé.

**Déroulé ou états lus.** La porte et la campagne font le message à partir du déroulé
(`latent_rollout`) ; les états lus en teacher forcing (`sender_states`) restent la cible de
l'entraînement du lien externe (spec, § Le lien externe).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

INNER_MSE_WEIGHT = 0.1  # perte du lien interne : cosinus, plus 0,1 de MSE (spec A4)


def load_frozen(model_dir: str, device: str = "cuda", dtype=torch.bfloat16):
    """La partie texte du modèle, gelée : aucun gradient ne s'accumule dans ses poids."""
    from .hf_engine import load_text_model
    return load_text_model(model_dir, device, dtype).requires_grad_(False)


def last_hidden(model, embeds: torch.Tensor) -> torch.Tensor:
    """États de dernière couche (1, L, H), sans les logits."""
    return model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state


def head_logits(model, hidden: torch.Tensor) -> torch.Tensor:
    """La tête du modèle, plafonnement final des logits compris (30 pour gemma-4)."""
    logits = model.lm_head(hidden)
    cap = model.config.final_logit_softcapping
    return logits if cap is None else torch.tanh(logits / cap) * cap


def embed(model, ids: list[int]) -> torch.Tensor:
    """Plongements (1, L, H) : ceux de la couche d'entrée, facteur d'échelle compris."""
    if not ids:  # une liste vide donnerait un tenseur float, puis une erreur obscure
        raise ValueError("aucun token à plonger")
    return model.get_input_embeddings()(torch.tensor([ids], dtype=torch.long, device=model.device))


def sender_states(model, ids: list[int], cut: int, n: int) -> torch.Tensor:
    """Les n états de l'émetteur, des positions cut - 1 à cut + n - 2 (moins s'il n'y a pas
    assez de tokens), en (k, H). Le calcul s'arrête à la dernière position gardée : par
    l'attention causale, la suite du tour n'y change rien."""
    if not 0 < cut < len(ids):
        raise ValueError("la coupure doit tomber dans le tour")
    with torch.no_grad():
        return last_hidden(model, embed(model, ids[:cut - 1 + n]))[0, cut - 1:]


def latent_rollout(model, inner, ids: list[int], cut: int, m: int) -> torch.Tensor:
    """Les m états (m, H) du déroulé latent de l'émetteur depuis le préfixe `ids[:cut]` : le
    premier est celui de la position cut - 1 (le premier de `sender_states`), chacun des
    suivants vient de l'entrée que le lien interne a faite du précédent. Même calcul
    qu'`autoregressive_latent_rollout` du dépôt, mais avec le cache KV : le dépôt refait une
    passe complète par pas, soit environ 30 s par message sur un préfixe de 4 400 tokens."""
    if not 0 < cut <= len(ids):
        raise ValueError("la coupure doit tomber dans le tour")
    if m < 1:
        raise ValueError("le déroulé demande au moins un pas")
    with torch.no_grad():
        out = model.model(inputs_embeds=embed(model, ids[:cut]), use_cache=True)
        h = out.last_hidden_state[0, -1]
        states = [h]
        for _ in range(m - 1):
            x = inner(h.float()).to(model.dtype)[None, None]  # une seule position
            out = model.model(inputs_embeds=x, past_key_values=out.past_key_values, use_cache=True)
            h = out.last_hidden_state[0, -1]
            states.append(h)
        return torch.stack(states)


def prompt_embeds(model, ids: list[int], slot: tuple[int, torch.Tensor] | None = None) -> torch.Tensor:
    """Plongements (1, L, H) d'un prompt ; avec `slot` (indice, m vecteurs), les vecteurs
    remplacent ceux des tokens de remplissage. Le résultat reste dérivable par rapport aux
    vecteurs : c'est par là que le gradient atteint le lien externe."""
    with torch.no_grad():
        e = embed(model, ids)
    if slot is None:
        return e
    start, vectors = slot
    # hors du prompt, torch.cat donnerait sans bruit un prompt d'une autre longueur
    if start < 0 or start + len(vectors) > len(ids):
        raise ValueError("l'emplacement du message latent sort du prompt")
    vectors = vectors.to(e.device, e.dtype)[None]
    return torch.cat([e[:, :start], vectors, e[:, start + vectors.shape[1]:]], dim=1)


def completion_loss(model, prompt: torch.Tensor, target_ids: list[int], chunk: int = 512) -> torch.Tensor:
    """Entropie croisée moyenne, par token, de la complétion `target_ids` après le prompt
    (1, P, H), en teacher forcing. Les logits sont calculés par morceaux de `chunk`
    positions et recalculés à la rétropropagation : ceux de 2 500 tokens sur 262 144 entrées
    de vocabulaire ne tiendraient pas tous en mémoire.

    Pour rétropropager une réponse de 2 500 tokens sur une A40, l'appelant doit en plus
    activer le checkpointing de transformers
    (`model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`)
    et passer le modèle en `train()` : sinon, les activations des 48 couches ne tiennent pas
    en mémoire."""
    if not target_ids:
        raise ValueError("complétion vide : pas de perte à calculer")
    with torch.no_grad():
        # le dernier token n'est l'entrée de personne ; un seul token n'ajoute aucune entrée
        rest = [embed(model, target_ids[:-1])] if len(target_ids) > 1 else []
    h = last_hidden(model, torch.cat([prompt, *rest], dim=1))[0, prompt.shape[1] - 1:]
    target = torch.tensor(target_ids, device=h.device)

    def ce_sum(hidden, labels):
        return F.cross_entropy(head_logits(model, hidden).float(), labels, reduction="sum")

    total = sum(checkpoint(ce_sum, h[i:i + chunk], target[i:i + chunk], use_reentrant=False)
                for i in range(0, len(target_ids), chunk))
    return total / len(target_ids)


def inner_loss(model, adapter, ids: list[int], start: int) -> tuple[torch.Tensor, float, float]:
    """Perte du lien interne sur un tour : pour chaque token de la complétion (à partir de
    l'indice `start`), entre le lien appliqué à l'état de la position qui le précède et son
    plongement. Rend (perte, cosinus, MSE)."""
    if not 0 < start < len(ids):  # sinon, le découpage donnerait des tranches vides ou décalées
        raise ValueError("la complétion doit commencer dans le tour, après au moins un token")
    with torch.no_grad():
        e = embed(model, ids)
        h = last_hidden(model, e)[0, start - 1:-1]
    pred, target = adapter(h.float()), e[0, start:].float()
    cos = (1 - F.cosine_similarity(pred, target, dim=-1)).mean()
    mse = (pred - target).pow(2).mean(dim=-1).mean()
    return cos + INNER_MSE_WEIGHT * mse, cos.item(), mse.item()
