"""Tests des liens de RecursiveMAS (chase/llm/links.py), sur CPU, à petite largeur.

Sautés sans torch. Le test de chargement croisé avec les classes du dépôt RecursiveMAS est
sauté sans RECURSIVEMAS_REPO (un clone du dépôt, commit 38f7da4).
"""

from __future__ import annotations

import os
import sys

import pytest

torch = pytest.importorskip("torch")

from chase.llm import links  # noqa: E402

INNER_KEYS = {f"{m}.{p}" for m in ("proj1", "proj2", "pre_ln", "post_ln") for p in ("weight", "bias")}
OUTER_KEYS = {f"{m}.{p}" for m in ("proj1", "proj2", "ln_source", "ln_target", "residual_proj")
              for p in ("weight", "bias")}


def test_weight_names_are_those_of_the_recursivemas_repo():
    assert set(links.Adapter(8).state_dict()) == INNER_KEYS
    assert set(links.CrossModelAdapter(8, 8).state_dict()) == OUTER_KEYS


def test_the_outer_link_of_gemma4_has_about_74m_parameters():
    """3 840 → 7 680 → 3 840, plus le résiduel (spec A4, § Le lien externe)."""
    with torch.device("meta"):
        n = sum(p.numel() for p in links.CrossModelAdapter(3840, 3840).parameters())
    assert 73_000_000 < n < 75_000_000


def test_inner_link_is_a_residual_mlp_between_two_layer_norms():
    torch.manual_seed(0)
    a = links.Adapter(8).eval()
    x = torch.randn(3, 8)
    expected = a.post_ln(x + a.proj2(torch.nn.functional.gelu(a.proj1(a.pre_ln(x)))))
    assert torch.equal(a(x), expected)


def test_message_keeps_the_first_m_states_and_casts_to_the_embedding_type():
    torch.manual_seed(0)
    inner, outer = links.Adapter(8), links.CrossModelAdapter(8, 8)
    states = torch.randn(10, 8, dtype=torch.bfloat16)
    out = links.message(inner, outer, states, 4, torch.bfloat16)
    assert out.shape == (4, 8) and out.dtype == torch.bfloat16
    assert torch.equal(out, outer(inner(states.float()))[:4].to(torch.bfloat16))


def test_links_round_trip_and_fingerprint(tmp_path):
    torch.manual_seed(0)
    inner, outer = links.Adapter(8), links.CrossModelAdapter(8, 8)
    links.save_inner(inner, str(tmp_path))
    links.save_outer(outer, str(tmp_path))
    x = torch.randn(2, 8)
    assert torch.equal(links.load_inner(str(tmp_path), 8)(x), inner(x))
    assert torch.equal(links.load_outer(str(tmp_path), 8)(x), outer(x))
    assert not any(p.requires_grad for p in links.load_outer(str(tmp_path), 8).parameters())
    first = links.fingerprint(str(tmp_path))
    with torch.no_grad():
        outer.proj1.bias[0] += 1
    links.save_outer(outer, str(tmp_path))
    assert links.fingerprint(str(tmp_path)) != first


def test_writes_are_atomic_and_leave_no_temporary_file(tmp_path, monkeypatch):
    links.atomic_write_text(tmp_path / "a.json", '{"x": 1}')
    links.atomic_save({"w": torch.ones(2)}, tmp_path / "w.pt")
    assert (tmp_path / "a.json").read_text(encoding="utf-8") == '{"x": 1}'
    assert torch.equal(torch.load(tmp_path / "w.pt")["w"], torch.ones(2))
    links.save_inner(links.Adapter(8), str(tmp_path))
    links.save_outer(links.CrossModelAdapter(8, 8), str(tmp_path))
    assert not list(tmp_path.rglob("*.tmp"))
    # une écriture interrompue laisse l'ancien fichier entier
    before = (tmp_path / "outer.pt").read_bytes()

    def crash(obj, f):
        open(f, "wb").write(b"moitie")
        raise OSError("disque plein")

    monkeypatch.setattr(links.torch, "save", crash)
    with pytest.raises(OSError):
        links.save_outer(links.CrossModelAdapter(8, 8), str(tmp_path))
    assert (tmp_path / "outer.pt").read_bytes() == before
    assert not list(tmp_path.rglob("*.tmp"))


def test_the_inner_config_is_written_before_the_weights(tmp_path, monkeypatch):
    """Un adapter.pt présent est complet, et sa configuration aussi."""
    order = []
    real = os.replace
    monkeypatch.setattr(links.os, "replace", lambda src, dst: (order.append(os.path.basename(dst)),
                                                               real(src, dst)))
    links.save_inner(links.Adapter(8), str(tmp_path))
    assert order == ["adapter_config.json", "adapter.pt"]


REPO = os.environ.get("RECURSIVEMAS_REPO")


@pytest.mark.skipif(not REPO, reason="RECURSIVEMAS_REPO (clone de RecursiveMAS) absent")
def test_the_repo_classes_load_our_weights_and_compute_the_same(tmp_path):
    sys.path.insert(0, os.path.join(REPO, "train"))
    try:
        from model import Adapter, CrossModelAdapter
    finally:
        sys.path.pop(0)
    torch.manual_seed(0)
    inner, outer = links.Adapter(8), links.CrossModelAdapter(8, 8)
    theirs_in, theirs_out = Adapter(8, "2layer_ln_res"), CrossModelAdapter(8, 8, "2layer_ln_res")
    theirs_in.load_state_dict(inner.state_dict(), strict=True)
    theirs_out.load_state_dict(outer.state_dict(), strict=True)
    x = torch.randn(3, 8)
    assert torch.equal(theirs_in(x), inner(x)) and torch.equal(theirs_out(x), outer(x))
