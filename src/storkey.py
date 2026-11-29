"""Storkey Hopfield associative memory: energy, prediction, and learning rule.

The classical Storkey (1997) update stores pattern ξ ∈ R^D via

    h = W ξ
    ΔW = (1/D) (ξ ξᵀ − ξ hᵀ − h ξᵀ)

followed by symmetrization. This is *not* gradient descent on E_hop; it is
the closed-form local learning rule that improves capacity over Hebbian
storage.

During predictive-coding inference the same W defines an attractor energy

    E_hop = (1 / 2D) zᵀ (W² − W) z

which is added to the PC prediction-error energy. The forward prediction
blends the upstream probe with a Hopfield projection (FabricPC-style):

    μ = tanh( probe/(1+s) + (probe W) s/(1+s) )
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp


def prepare_weights(w: jnp.ndarray, *, zero_diagonal: bool = False) -> jnp.ndarray:
    """Enforce symmetry (and optionally zero diagonal) on W."""
    w = 0.5 * (w + w.T)
    if zero_diagonal:
        d = w.shape[0]
        w = w * (1.0 - jnp.eye(d, dtype=w.dtype))
    return w


def hopfield_prediction(
    probe: jnp.ndarray,
    w: jnp.ndarray,
    strength: jnp.ndarray | float,
) -> jnp.ndarray:
    """Strength-weighted residual + Hopfield projection, then tanh.

    At s=0 this is identity (through tanh). As s grows, probe @ W dominates.
    """
    w = prepare_weights(w)
    s = jnp.asarray(strength, dtype=probe.dtype)
    blend = 1.0 / (1.0 + s)
    pre = probe * blend + (probe @ w) * (1.0 - blend)
    return jnp.tanh(pre)


def hopfield_energy(z: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """Per-sample Hopfield attractor energy (1/2D) zᵀ(W²−W)z."""
    w = prepare_weights(w)
    wz = z @ w
    d = z.shape[-1]
    return (0.5 / d) * jnp.sum(wz * (wz - z), axis=-1)


def hopfield_energy_grad(z: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """Analytic gradient dE_hop/dz = (1/D)(W² − W)z (with symmetric W)."""
    w = prepare_weights(w)
    d = z.shape[-1]
    # (W² - W) z = W (W z) - W z
    wz = z @ w
    return (wz @ w - wz) / d


def storkey_update(
    w: jnp.ndarray,
    patterns: jnp.ndarray,
    *,
    learning_rate: float = 1.0,
) -> jnp.ndarray:
    """Apply one batch of the classical Storkey learning rule.

    Args:
        w: Current (D, D) weight matrix.
        patterns: Batch of patterns to store, shape (B, D).
        learning_rate: Multiplicative step size on the mean Storkey increment.

    Returns:
        Updated symmetric weight matrix.
    """
    w_sym = prepare_weights(w)
    d = patterns.shape[-1]
    # Local fields h = W ξ  (row-vector convention: h = ξ @ W)
    fields = patterns @ w_sym

    def single_delta(xi: jnp.ndarray, hi: jnp.ndarray) -> jnp.ndarray:
        return (jnp.outer(xi, xi) - jnp.outer(xi, hi) - jnp.outer(hi, xi)) / d

    deltas = jax.vmap(single_delta)(patterns, fields)
    mean_delta = jnp.mean(deltas, axis=0)
    w_new = w_sym + learning_rate * mean_delta
    return prepare_weights(w_new)


def retrieve(
    probe: jnp.ndarray,
    w: jnp.ndarray,
    *,
    strength: float = 2.0,
    steps: int = 20,
    step_size: float = 0.05,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Gradient descent on E_hop from a probe; returns (final_z, energy_trace).

    Used for associative-retrieval metrics, independent of the PC stack.
    """
    w = prepare_weights(w)
    z0 = jnp.tanh(probe)

    def body(z, _):
        g = hopfield_energy_grad(z, w) * strength
        z_next = jnp.tanh(z - step_size * g)
        e = jnp.mean(hopfield_energy(z_next, w) * strength)
        return z_next, e

    z_final, energy_trace = jax.lax.scan(body, z0, None, length=steps)
    return z_final, energy_trace


def retrieval_cosine(probe: jnp.ndarray, retrieved: jnp.ndarray) -> jnp.ndarray:
    """Mean cosine similarity between probe and retrieved states."""
    p = probe.reshape(probe.shape[0], -1)
    r = retrieved.reshape(retrieved.shape[0], -1)
    p_n = p / (jnp.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
    r_n = r / (jnp.linalg.norm(r, axis=1, keepdims=True) + 1e-8)
    return jnp.mean(jnp.sum(p_n * r_n, axis=1))
