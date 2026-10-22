"""Liens de RecursiveMAS (jalon 3, A4) : le lien interne et le lien externe.

Classes réécrites d'après `train/model.py` du dépôt RecursiveMAS (commit 38f7da4), pour
les seuls types du papier, avec les mêmes noms de poids : un fichier écrit ici se charge
dans `Adapter` et `CrossModelAdapter` du dépôt, et réciproquement. On ne dépend ni de son
`transformers` épinglé à 5.3.0, ni de ses schémas à trois agents.

- Le lien interne (« ln_res_adapter ») transforme l'état caché de dernière couche d'une
  position en plongement du token suivant : c'est lui qui fait le déroulé latent.
- Le lien externe (« outer_ln_res_adapter », 3 840 → 7 680 → 3 840 plus le résiduel,
  environ 74 M de paramètres) porte le message de l'émetteur dans l'espace d'entrée du
  récepteur.

Les liens restent en fp32 ; le message sort au type des plongements du modèle.

Un dossier de liens contient `inner/adapter.pt` et `inner/adapter_config.json` (le format
du dépôt), puis `outer.pt` une fois le lien externe entraîné, et `links.json` (réglages et
historique de l'entraînement).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn

INNER_TYPE = "ln_res_adapter"
OUTER_TYPE = "outer_ln_res_adapter"


class Adapter(nn.Module):
    """Lien interne : x + MLP(LN(x)), puis LN."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.adapter_type = INNER_TYPE
        self.proj1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(hidden_size, hidden_size)
        self.pre_ln = nn.LayerNorm(hidden_size)
        self.post_ln = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.post_ln(x + self.proj2(self.act(self.proj1(self.pre_ln(x)))))


class CrossModelAdapter(nn.Module):
    """Lien externe : LN(MLP(LN(x)) + Wx), la couche cachée deux fois plus large que la sortie."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.adapter_type = OUTER_TYPE
        self.in_dim, self.out_dim = in_dim, out_dim
        self.proj1 = nn.Linear(in_dim, 2 * out_dim)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(2 * out_dim, out_dim)
        self.ln_source = nn.LayerNorm(in_dim)
        self.ln_target = nn.LayerNorm(out_dim)
        self.residual_proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.proj2(self.act(self.proj1(self.ln_source(x)))) + self.residual_proj(x)
        return self.ln_target(out)


def message(inner: Adapter, outer: CrossModelAdapter, states: torch.Tensor, m: int,
            dtype: torch.dtype) -> torch.Tensor:
    """Les m premiers états de l'émetteur (comme `trim_latent` du dépôt), passés par le lien
    interne puis par le lien externe : le message, au type des plongements du récepteur.
    Couper avant les liens ou après donne le même résultat : ils agissent position par
    position."""
    return outer(inner(states[:m].float())).to(dtype)


# --- fichiers -------------------------------------------------------------------

def _atomic(path, write) -> None:
    """`write(tmp)` écrit dans `path.tmp`, que `os.replace` met ensuite à la place de `path` :
    un pod coupé en pleine écriture laisse l'ancien fichier entier, jamais un fichier tronqué."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_save(obj, path) -> None:
    """`torch.save`, de façon atomique."""
    _atomic(path, lambda tmp: torch.save(obj, tmp))


def atomic_write_text(path, text: str) -> None:
    """Un fichier texte UTF-8, écrit de façon atomique."""
    _atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def save_inner(adapter: Adapter, links_dir: str) -> None:
    # la configuration d'abord : un adapter.pt présent est complet, et sa configuration aussi
    out = Path(links_dir) / "inner"
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "adapter_config.json", json.dumps({"adapter_type": INNER_TYPE}, indent=2))
    atomic_save(adapter.state_dict(), out / "adapter.pt")


def save_outer(adapter: CrossModelAdapter, links_dir: str) -> None:
    Path(links_dir).mkdir(parents=True, exist_ok=True)
    atomic_save(adapter.state_dict(), Path(links_dir) / "outer.pt")


def load_inner(links_dir: str, hidden_size: int, device="cpu") -> Adapter:
    """Le lien interne, gelé."""
    config = json.loads((Path(links_dir) / "inner" / "adapter_config.json").read_text(encoding="utf-8"))
    if config["adapter_type"] != INNER_TYPE:
        raise ValueError(f"lien interne de type {config['adapter_type']}, {INNER_TYPE} attendu")
    adapter = Adapter(hidden_size)
    adapter.load_state_dict(torch.load(Path(links_dir) / "inner" / "adapter.pt", map_location="cpu"),
                            strict=True)
    return adapter.to(device).eval().requires_grad_(False)


def load_outer(links_dir: str, hidden_size: int, device="cpu") -> CrossModelAdapter:
    """Le lien externe, gelé."""
    adapter = CrossModelAdapter(hidden_size, hidden_size)
    adapter.load_state_dict(torch.load(Path(links_dir) / "outer.pt", map_location="cpu"), strict=True)
    return adapter.to(device).eval().requires_grad_(False)


def fingerprint(links_dir: str) -> str:
    """Empreinte des poids des deux liens : la porte et la campagne la notent, et une
    reprise avec d'autres liens est refusée."""
    h = hashlib.sha256()
    for name in ("inner/adapter.pt", "outer.pt"):
        h.update((Path(links_dir) / name).read_bytes())
    return h.hexdigest()[:16]
