"""Unit and smoke tests for Vanilla PC and Storkey-Hopfield PC."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import init_storkey_params, init_vanilla_params
from src.predictive_coding import (
    build_jitted,
    gaussian_energy,
    infer_storkey,
    infer_vanilla,
    pack_storkey,
    pack_vanilla,
)
from src.storkey import (
    hopfield_energy,
    hopfield_energy_grad,
    hopfield_prediction,
    prepare_weights,
    storkey_update,
)


# ---------------------------------------------------------------------------
# Storkey rule
# ---------------------------------------------------------------------------

def test_prepare_weights_symmetric():
    key = jax.random.PRNGKey(0)
    w = jax.random.normal(key, (16, 16))
    ws = prepare_weights(w)
    assert jnp.allclose(ws, ws.T, atol=1e-6)


def test_storkey_update_preserves_symmetry():
    key = jax.random.PRNGKey(1)
    k1, k2 = jax.random.split(key)
    w = prepare_weights(jax.random.normal(k1, (32, 32)) * 0.01)
    patterns = jnp.tanh(jax.random.normal(k2, (8, 32)))
    w_new = storkey_update(w, patterns, learning_rate=0.1)
    assert w_new.shape == (32, 32)
    assert jnp.allclose(w_new, w_new.T, atol=1e-5)


def test_storkey_update_not_zero_for_nonzero_patterns():
    key = jax.random.PRNGKey(2)
    w = jnp.zeros((16, 16))
    patterns = jnp.tanh(jax.random.normal(key, (4, 16)))
    w_new = storkey_update(w, patterns, learning_rate=1.0)
    assert float(jnp.linalg.norm(w_new)) > 0.0


def test_storkey_differs_from_hebbian():
    """Storkey includes local-field corrections absent from plain Hebbian."""
    key = jax.random.PRNGKey(3)
    k1, k2 = jax.random.split(key)
    w = prepare_weights(jax.random.normal(k1, (20, 20)) * 0.05)
    xi = jnp.tanh(jax.random.normal(k2, (1, 20)))
    d = 20
    hebb = jnp.outer(xi[0], xi[0]) / d
    fields = xi @ w
    storkey = (
        jnp.outer(xi[0], xi[0]) - jnp.outer(xi[0], fields[0]) - jnp.outer(fields[0], xi[0])
    ) / d
    assert not jnp.allclose(hebb, storkey, atol=1e-6)


def test_hopfield_energy_grad_matches_autodiff():
    key = jax.random.PRNGKey(4)
    k1, k2 = jax.random.split(key)
    w = prepare_weights(jax.random.normal(k1, (24, 24)) * 0.02)
    z = jnp.tanh(jax.random.normal(k2, (5, 24)))

    def e_mean(z_):
        return jnp.mean(hopfield_energy(z_, w))

    g_auto = jax.grad(e_mean)(z)
    g_analytic = hopfield_energy_grad(z, w) / z.shape[0]
    # Mean over batch in autodiff scales by 1/B; analytic is per-sample.
    # Compare on sum of energies instead:
    def e_sum(z_):
        return jnp.sum(hopfield_energy(z_, w))

    g_auto = jax.grad(e_sum)(z)
    g_analytic = hopfield_energy_grad(z, w)
    assert jnp.allclose(g_auto, g_analytic, atol=1e-4, rtol=1e-4)


def test_hopfield_prediction_identity_at_zero_strength():
    key = jax.random.PRNGKey(5)
    k1, k2 = jax.random.split(key)
    w = prepare_weights(jax.random.normal(k1, (16, 16)))
    probe = jax.random.normal(k2, (4, 16))
    mu = hopfield_prediction(probe, w, 0.0)
    assert jnp.allclose(mu, jnp.tanh(probe), atol=1e-5)


# ---------------------------------------------------------------------------
# Predictive coding
# ---------------------------------------------------------------------------

def test_vanilla_init_shapes():
    params = init_vanilla_params(jax.random.PRNGKey(0))
    assert len(params["layers"]) == 3
    assert params["layers"][0]["w"].shape == (784, 256)
    assert params["layers"][1]["w"].shape == (256, 128)
    assert params["layers"][2]["w"].shape == (128, 10)


def test_storkey_init_shapes():
    params = init_storkey_params(jax.random.PRNGKey(0))
    assert params["hopfield"]["w"].shape == (128, 128)
    assert jnp.allclose(params["hopfield"]["w"], params["hopfield"]["w"].T)
    assert params["layers"][2]["w"].shape == (128, 10)


def test_vanilla_inference_reduces_energy():
    key = jax.random.PRNGKey(10)
    params = init_vanilla_params(key)
    x = jax.random.uniform(jax.random.PRNGKey(11), (16, 784))
    y = jax.nn.one_hot(jax.random.randint(jax.random.PRNGKey(12), (16,), 0, 10), 10)
    zs, e_trace = infer_vanilla(
        x, y, params["layers"], infer_steps=10, eta_infer=0.05, output_clamped=True
    )
    assert e_trace.shape == (10,)
    assert float(e_trace[-1]) <= float(e_trace[0]) + 1e-3
    assert zs[0].shape == (16, 784)
    assert zs[1].shape == (16, 256)


def test_storkey_inference_reduces_energy():
    key = jax.random.PRNGKey(20)
    params = init_storkey_params(key)
    x = jax.random.uniform(jax.random.PRNGKey(21), (16, 784))
    y = jax.nn.one_hot(jax.random.randint(jax.random.PRNGKey(22), (16,), 0, 10), 10)
    zs, e_trace = infer_storkey(
        x,
        y,
        params["layers"],
        params["hopfield"]["w"],
        params["strength"],
        infer_steps=10,
        eta_infer=0.05,
        output_clamped=True,
    )
    assert e_trace.shape == (10,)
    assert float(e_trace[-1]) <= float(e_trace[0]) + 1e-3
    assert zs[3].shape == (16, 128)


def test_gaussian_energy_nonnegative():
    z = jnp.ones((4, 8))
    mu = jnp.zeros((4, 8))
    e = gaussian_energy(z, mu)
    assert jnp.all(e >= 0)
    assert jnp.allclose(e, 0.5 * 8)


def test_jit_train_smoke_vanilla():
    fns = build_jitted(infer_steps=3, eta_infer=0.05, storkey_lr=0.05)
    params = init_vanilla_params(jax.random.PRNGKey(0))
    layers = params["layers"]
    opt_state = fns["optimizer"].init(layers)
    x = jax.random.uniform(jax.random.PRNGKey(1), (8, 784))
    y = jax.nn.one_hot(jnp.arange(8) % 10, 10)
    layers2, opt_state2, m = fns["train_vanilla"](layers, opt_state, x, y)
    assert "acc" in m
    assert layers2[0]["w"].shape == layers[0]["w"].shape
    logits, probs, zs, e = fns["predict_vanilla"](layers2, x)
    assert probs.shape == (8, 10)
    assert jnp.allclose(probs.sum(axis=-1), 1.0, atol=1e-4)


def test_jit_train_smoke_storkey():
    fns = build_jitted(infer_steps=3, eta_infer=0.05, storkey_lr=0.05)
    params = init_storkey_params(jax.random.PRNGKey(0))
    layers = params["layers"]
    w = params["hopfield"]["w"]
    s = params["strength"]
    opt_state = fns["optimizer"].init(layers)
    x = jax.random.uniform(jax.random.PRNGKey(1), (8, 784))
    y = jax.nn.one_hot(jnp.arange(8) % 10, 10)
    layers2, w2, opt_state2, m = fns["train_storkey"](layers, w, s, opt_state, x, y)
    assert "hopfield_energy" in m
    assert w2.shape == (128, 128)
    logits, probs, zs, e = fns["predict_storkey"](layers2, w2, s, x)
    assert probs.shape == (8, 10)


def test_pack_helpers():
    v = pack_vanilla([{"w": jnp.zeros((2, 2)), "b": jnp.zeros(2)}])
    assert v["type"] == "vanilla"
    s = pack_storkey(
        [{"w": jnp.zeros((2, 2)), "b": jnp.zeros(2)}],
        jnp.eye(2),
        jnp.asarray(2.0),
    )
    assert s["type"] == "storkey"
    assert s["hopfield"]["w"].shape == (2, 2)


def test_reproducibility_same_seed():
    fns = build_jitted(infer_steps=2, eta_infer=0.05)

    def one_step(seed):
        params = init_vanilla_params(jax.random.PRNGKey(seed))
        layers = params["layers"]
        opt_state = fns["optimizer"].init(layers)
        x = jax.random.uniform(jax.random.PRNGKey(seed + 1), (4, 784))
        y = jax.nn.one_hot(jnp.arange(4), 10)
        layers, _, m = fns["train_vanilla"](layers, opt_state, x, y)
        return float(m["loss"]), np.asarray(layers[0]["w"])

    loss_a, w_a = one_step(42)
    loss_b, w_b = one_step(42)
    assert loss_a == pytest.approx(loss_b)
    assert np.allclose(w_a, w_b)
