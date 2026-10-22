"""Tests des calculs du canal latent (chase/llm/latent.py) sur le gemma-4 miniature, en fp32
sur CPU. Sautés sans torch, transformers ou GEMMA4_HF_DIR (fixture tiny_gemma_dir)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from chase.llm import latent  # noqa: E402
from chase.llm.links import Adapter  # noqa: E402

IDS = list(range(100, 160))  # 60 tokens quelconques


@pytest.fixture(scope="module")
def model(tiny_gemma_dir):
    return latent.load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)


def _reference_logits(model, embeds):
    return model(inputs_embeds=embeds).logits  # plafonnement compris


def test_last_hidden_is_the_last_layer_after_the_final_norm(model):
    e = latent.embed(model, IDS)
    with torch.no_grad():
        ref = model(inputs_embeds=e, output_hidden_states=True).hidden_states[-1]
        assert torch.equal(latent.last_hidden(model, e), ref)


def test_head_logits_apply_the_final_softcapping(model):
    assert model.config.final_logit_softcapping == 30.0
    e = latent.embed(model, IDS)
    with torch.no_grad():
        ours = latent.head_logits(model, latent.last_hidden(model, e))
        assert torch.allclose(ours, _reference_logits(model, e), atol=1e-5)


def test_sender_states_start_at_the_last_position_before_the_cut(model):
    e = latent.embed(model, IDS)
    with torch.no_grad():
        full = latent.last_hidden(model, e)[0]
    states = latent.sender_states(model, IDS, cut=40, n=8)
    assert states.shape == (8, model.config.hidden_size)
    assert torch.allclose(states, full[39:47], atol=1e-5)
    assert latent.sender_states(model, IDS, cut=40, n=128).shape[0] == 21  # tout ce qui reste


def test_prompt_embeds_put_the_vectors_in_place_and_carry_their_gradient(model):
    true = latent.embed(model, IDS[10:14])[0].detach().clone().requires_grad_(True)
    holed = IDS[:10] + [0] * 4 + IDS[14:]
    e = latent.prompt_embeds(model, holed, (10, true))
    assert torch.equal(e, latent.embed(model, IDS))
    e.sum().backward()
    assert true.grad is not None and torch.equal(true.grad, torch.ones_like(true))


def test_completion_loss_is_the_mean_cross_entropy_of_the_target_tokens(model):
    prompt, target = IDS[:40], IDS[40:]
    full = latent.embed(model, IDS)
    with torch.no_grad():
        logits = _reference_logits(model, full)[0, 39:-1]
        ref = F.cross_entropy(logits, torch.tensor(target))
        for chunk in (3, 512):
            ours = latent.completion_loss(model, latent.embed(model, prompt), target, chunk=chunk)
            assert torch.allclose(ours, ref, atol=1e-5)


def _receiver_grad(model, v0, chunk):
    v = v0.clone().requires_grad_(True)
    prompt = latent.prompt_embeds(model, IDS[:10] + [0] * 4 + IDS[14:40], (10, v))
    latent.completion_loss(model, prompt, IDS[40:], chunk=chunk).backward()
    return v.grad


def test_the_receiver_loss_reaches_the_injected_vectors_not_the_model(model):
    torch.manual_seed(0)
    v0 = torch.randn(4, model.config.hidden_size)
    plain = _receiver_grad(model, v0, chunk=512)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    try:
        checkpointed = _receiver_grad(model, v0, chunk=7)
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
    assert checkpointed is not None and checkpointed.abs().sum() > 0
    # le checkpointing et la taille des morceaux ne changent que la mémoire, pas le gradient
    assert torch.allclose(checkpointed, plain, atol=1e-5)
    assert all(p.grad is None for p in model.parameters())


def test_the_latent_guards_refuse_bad_indices(model):
    with pytest.raises(ValueError):
        latent.embed(model, [])
    v = torch.zeros(4, model.config.hidden_size)
    for start in (-1, len(IDS) - 3):
        with pytest.raises(ValueError):
            latent.prompt_embeds(model, IDS, (start, v))
    with pytest.raises(ValueError):
        latent.completion_loss(model, latent.embed(model, IDS[:10]), [])
    adapter = Adapter(model.config.hidden_size)
    for start in (0, len(IDS)):
        with pytest.raises(ValueError):
            latent.inner_loss(model, adapter, IDS, start)


def test_inner_loss_pairs_each_state_with_the_next_embedding(model):
    torch.manual_seed(0)
    adapter = Adapter(model.config.hidden_size)
    loss, cos, mse = latent.inner_loss(model, adapter, IDS, start=40)
    e = latent.embed(model, IDS)
    with torch.no_grad():
        h = latent.last_hidden(model, e)[0]
        pred, tgt = adapter(h[39:-1]), e[0, 40:]
    ref_cos = (1 - F.cosine_similarity(pred, tgt, dim=-1)).mean().item()
    ref_mse = (pred - tgt).pow(2).mean(dim=-1).mean().item()
    assert cos == pytest.approx(ref_cos, rel=1e-5) and mse == pytest.approx(ref_mse, rel=1e-5)
    assert loss.item() == pytest.approx(ref_cos + 0.1 * ref_mse, rel=1e-5)
    loss.backward()
    assert all(p.grad is not None for p in adapter.parameters())
    assert all(p.grad is None for p in model.parameters())


# --- le déroulé latent ------------------------------------------------------------

def _rollout_without_cache(model, inner, ids, cut, m):
    """Le déroulé du dépôt (`autoregressive_latent_rollout`) : une passe complète par pas."""
    with torch.no_grad():
        e = latent.embed(model, ids[:cut])
        states = []
        for _ in range(m):
            h = latent.last_hidden(model, e)[0, -1]
            states.append(h)
            e = torch.cat([e, inner(h.float()).to(e.dtype)[None, None]], dim=1)
        return torch.stack(states)


@pytest.fixture(scope="module")
def inner(model):
    torch.manual_seed(1)
    return Adapter(model.config.hidden_size)


def test_the_rollout_starts_at_the_first_sender_state(model, inner):
    states = latent.latent_rollout(model, inner, IDS, cut=40, m=6)
    assert states.shape == (6, model.config.hidden_size)
    assert torch.allclose(states[0], latent.sender_states(model, IDS, cut=40, n=1)[0], atol=1e-5)


def test_the_rollout_with_cache_is_the_rollout_without(tiny_gemma_dir, inner):
    """En fp64 : en fp32, l'arrondi des deux chemins (1e-5 au premier pas réinjecté) est
    amplifié à chaque pas par ce modèle et ce lien aléatoires, jusqu'à 1e-3 au sixième ;
    en fp64, les deux déroulés sont identiques."""
    model64 = latent.load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float64)
    ours = latent.latent_rollout(model64, inner, IDS, cut=40, m=6)
    assert ours.dtype == torch.float64
    assert torch.allclose(ours, _rollout_without_cache(model64, inner, IDS, 40, 6), atol=1e-4)


def test_a_shorter_rollout_is_a_prefix_of_a_longer_one(model, inner):
    long, short = (latent.latent_rollout(model, inner, IDS, cut=40, m=m) for m in (8, 3))
    assert torch.allclose(long[:3], short, atol=1e-5)


def test_the_rollout_accumulates_no_gradient(model, inner):
    states = latent.latent_rollout(model, inner, IDS, cut=40, m=4)
    assert not states.requires_grad
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in inner.parameters())
