"""Predictive coding inference and learning (Vanilla + Storkey-Hopfield).

Bilevel optimization
--------------------
Inner loop (inference, weights fixed):
    z ← z − η_infer ∂E/∂z

Outer loop (learning, states fixed at z*):
    Linear layers  — Optax AdamW on ∂E/∂θ from local prediction errors
    Hopfield W     — classical Storkey rule on the converged Hopfield latent

Energy
------
Hidden Linear nodes use Gaussian energy E = ½‖z − μ‖² with μ = σ(z_prev W + b).
The classifier uses cross-entropy between the clamped one-hot target and
softmax(z_prev W + b). The Storkey node adds s · E_hop on top of its PC term.

zs layout
---------
Vanilla:  (x, z1, z2, z_out)       layers: [784→256, 256→128, 128→10]
Storkey:  (x, z1, z_h, z_out)      layers: [784→128, 128→10]
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import optax

from src.models import STORKEY_LR
from src.storkey import hopfield_energy, hopfield_prediction, prepare_weights, storkey_update


# ---------------------------------------------------------------------------
# Energy functions
# ---------------------------------------------------------------------------

def _linear(z: jnp.ndarray, layer: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    return jax.nn.sigmoid(z @ layer["w"] + layer["b"])


def _gaussian(z: jnp.ndarray, mu: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * jnp.sum((z - mu) ** 2, axis=-1)


def _cross_entropy(target: jnp.ndarray, logits: jnp.ndarray) -> jnp.ndarray:
    return -jnp.sum(target * jax.nn.log_softmax(logits, axis=-1), axis=-1)


def vanilla_energy(
    zs: Tuple[jnp.ndarray, ...],
    layers: List[Dict[str, jnp.ndarray]],
    y_onehot: Optional[jnp.ndarray],
    *,
    output_clamped: bool,
) -> jnp.ndarray:
    # zs = (x, z1, z2, z_out)
    logits = zs[2] @ layers[2]["w"] + layers[2]["b"]
    e3 = _cross_entropy(y_onehot, logits) if output_clamped else _gaussian(zs[3], jax.nn.softmax(logits, axis=-1))
    return _gaussian(zs[1], _linear(zs[0], layers[0])) + _gaussian(zs[2], _linear(zs[1], layers[1])) + e3


def storkey_energy(
    zs: Tuple[jnp.ndarray, ...],
    layers: List[Dict[str, jnp.ndarray]],
    w_hop: jnp.ndarray,
    strength: jnp.ndarray,
    y_onehot: Optional[jnp.ndarray],
    *,
    output_clamped: bool,
) -> jnp.ndarray:
    # zs = (x, z1, z_h, z_out)
    logits = zs[2] @ layers[1]["w"] + layers[1]["b"]
    e_out = _cross_entropy(y_onehot, logits) if output_clamped else _gaussian(zs[-1], jax.nn.softmax(logits, axis=-1))
    return (
        _gaussian(zs[1], _linear(zs[0], layers[0]))
        + _gaussian(zs[2], hopfield_prediction(zs[1], w_hop, strength))
        + strength * hopfield_energy(zs[2], w_hop)
        + e_out
    )


# ---------------------------------------------------------------------------
# State initialisation
# ---------------------------------------------------------------------------

def _init_vanilla_states(x, y_onehot, layers, *, output_clamped):
    z1 = _linear(x, layers[0])
    z2 = _linear(z1, layers[1])
    z3 = y_onehot if output_clamped else jax.nn.softmax(z2 @ layers[2]["w"] + layers[2]["b"], axis=-1)
    return (x, z1, z2, z3)


def _init_storkey_states(x, y_onehot, layers, w_hop, strength, *, output_clamped):
    z1 = _linear(x, layers[0])
    z_h = hopfield_prediction(z1, w_hop, strength)
    z_out = y_onehot if output_clamped else jax.nn.softmax(z_h @ layers[1]["w"] + layers[1]["b"], axis=-1)
    return (x, z1, z_h, z_out)


# ---------------------------------------------------------------------------
# Inference loops
# ---------------------------------------------------------------------------

def infer_vanilla(x, y_onehot, layers, *, infer_steps=20, eta_infer=0.05, output_clamped=True):
    zs0 = _init_vanilla_states(x, y_onehot, layers, output_clamped=output_clamped)

    def energy_of(z1, z2, z3):
        return jnp.mean(vanilla_energy((x, z1, z2, z3), layers, y_onehot, output_clamped=output_clamped))

    def step(carry, _):
        z1, z2, z3 = carry
        if output_clamped:
            e, (g1, g2) = jax.value_and_grad(energy_of, argnums=(0, 1))(z1, z2, z3)
            z1, z2 = z1 - eta_infer * g1, z2 - eta_infer * g2
        else:
            e, (g1, g2, g3) = jax.value_and_grad(energy_of, argnums=(0, 1, 2))(z1, z2, z3)
            z1, z2, z3 = z1 - eta_infer * g1, z2 - eta_infer * g2, z3 - eta_infer * g3
        return (z1, z2, z3), e

    (z1, z2, z3), energy_trace = jax.lax.scan(step, (zs0[1], zs0[2], zs0[3]), None, length=infer_steps)
    return (x, z1, z2, z3), energy_trace


def infer_storkey(x, y_onehot, layers, w_hop, strength, *, infer_steps=20, eta_infer=0.05, output_clamped=True):
    zs0 = _init_storkey_states(x, y_onehot, layers, w_hop, strength, output_clamped=output_clamped)

    def energy_of(z1, zh, zout):
        return jnp.mean(storkey_energy((x, z1, zh, zout), layers, w_hop, strength, y_onehot, output_clamped=output_clamped))

    def step(carry, _):
        z1, zh, zout = carry
        if output_clamped:
            e, (g1, gh) = jax.value_and_grad(energy_of, argnums=(0, 1))(z1, zh, zout)
            z1, zh = z1 - eta_infer * g1, zh - eta_infer * gh
        else:
            e, (g1, gh, go) = jax.value_and_grad(energy_of, argnums=(0, 1, 2))(z1, zh, zout)
            z1, zh, zout = z1 - eta_infer * g1, zh - eta_infer * gh, zout - eta_infer * go
        return (z1, zh, zout), e

    (z1, zh, zout), energy_trace = jax.lax.scan(step, (zs0[1], zs0[2], zs0[3]), None, length=infer_steps)
    return (x, z1, zh, zout), energy_trace


# ---------------------------------------------------------------------------
# Weight loss functions
# ---------------------------------------------------------------------------

def vanilla_weight_loss(layers, zs, y_onehot):
    return jnp.mean(vanilla_energy(zs, layers, y_onehot, output_clamped=True))


def storkey_weight_loss(layers, zs, w_hop, strength, y_onehot):
    return jnp.mean(storkey_energy(zs, layers, jax.lax.stop_gradient(w_hop), strength, y_onehot, output_clamped=True))


# ---------------------------------------------------------------------------
# Train steps
# ---------------------------------------------------------------------------

def make_optimizer(lr: float = 1e-3, weight_decay: float = 0.1):
    return optax.adamw(learning_rate=lr, weight_decay=weight_decay)


def train_step_vanilla(layers, opt_state, x, y_onehot, optimizer, *, infer_steps, eta_infer):
    zs, e_trace = infer_vanilla(x, y_onehot, layers, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=True)
    loss, grads = jax.value_and_grad(vanilla_weight_loss)(layers, zs, y_onehot)
    updates, opt_state = optimizer.update(grads, opt_state, layers)
    layers = optax.apply_updates(layers, updates)
    logits = zs[2] @ layers[2]["w"] + layers[2]["b"]
    acc = jnp.mean((jnp.argmax(logits, axis=-1) == jnp.argmax(y_onehot, axis=-1)).astype(jnp.float32))
    return layers, opt_state, {"loss": loss, "acc": acc, "energy_init": e_trace[0], "energy_final": e_trace[-1], "energy_reduction": e_trace[0] - e_trace[-1]}


def train_step_storkey(layers, w_hop, strength, opt_state, x, y_onehot, optimizer, *, infer_steps, eta_infer, storkey_lr, lr=1e-3, w_weight_decay=0.0):
    zs, e_trace = infer_storkey(x, y_onehot, layers, w_hop, strength, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=True)
    loss, grads = jax.value_and_grad(lambda lyrs: storkey_weight_loss(lyrs, zs, w_hop, strength, y_onehot))(layers)
    updates, opt_state = optimizer.update(grads, opt_state, layers)
    layers = optax.apply_updates(layers, updates)

    w_new = storkey_update(w_hop, zs[2], learning_rate=storkey_lr)
    if w_weight_decay > 0.0:
        w_new = w_new * (1.0 - lr * w_weight_decay)

    _EPS = 1e-6
    eigvals_clip, eigvecs_clip = jnp.linalg.eigh(w_new)
    eigvals_clip = jnp.where((eigvals_clip > _EPS) & (eigvals_clip < 1.0 - _EPS), 1.0, eigvals_clip)
    w_new = prepare_weights((eigvecs_clip * eigvals_clip) @ eigvecs_clip.T)

    eigvals = jnp.linalg.eigvalsh(w_new)
    logits = zs[2] @ layers[1]["w"] + layers[1]["b"]
    acc = jnp.mean((jnp.argmax(logits, axis=-1) == jnp.argmax(y_onehot, axis=-1)).astype(jnp.float32))
    return layers, w_new, opt_state, {
        "loss": loss,
        "acc": acc,
        "energy_init": e_trace[0],
        "energy_final": e_trace[-1],
        "energy_reduction": e_trace[0] - e_trace[-1],
        "hopfield_energy": jnp.mean(hopfield_energy(zs[2], w_new) * strength),
        "w_norm": jnp.linalg.norm(w_new),
        "w_eig_min": jnp.min(eigvals),
        "w_eig_max": jnp.max(eigvals),
        "w_eig_degenerate_frac": jnp.mean((eigvals > _EPS) & (eigvals < 1.0 - _EPS)),
        "zs3_var": jnp.var(zs[2]),
    }


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

def predict_vanilla(layers, x, *, infer_steps, eta_infer):
    zs, e_trace = infer_vanilla(x, None, layers, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=False)
    logits = zs[2] @ layers[2]["w"] + layers[2]["b"]
    return logits, jax.nn.softmax(logits, axis=-1), zs, e_trace


def predict_storkey(layers, w_hop, strength, x, *, infer_steps, eta_infer):
    zs, e_trace = infer_storkey(x, None, layers, w_hop, strength, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=False)
    logits = zs[2] @ layers[1]["w"] + layers[1]["b"]
    return logits, jax.nn.softmax(logits, axis=-1), zs, e_trace


# ---------------------------------------------------------------------------
# JIT build
# ---------------------------------------------------------------------------

def build_jitted(infer_steps, eta_infer, storkey_lr=STORKEY_LR, lr=1e-3, weight_decay=0.1, w_weight_decay=0.0):
    optimizer = make_optimizer(lr=lr, weight_decay=weight_decay)

    @jax.jit
    def train_vanilla(layers, opt_state, x, y):
        return train_step_vanilla(layers, opt_state, x, y, optimizer, infer_steps=infer_steps, eta_infer=eta_infer)

    @jax.jit
    def train_storkey(layers, w_hop, strength, opt_state, x, y):
        return train_step_storkey(layers, w_hop, strength, opt_state, x, y, optimizer, infer_steps=infer_steps, eta_infer=eta_infer, storkey_lr=storkey_lr, lr=lr, w_weight_decay=w_weight_decay)

    @jax.jit
    def pred_vanilla(layers, x):
        return predict_vanilla(layers, x, infer_steps=infer_steps, eta_infer=eta_infer)

    @jax.jit
    def pred_storkey(layers, w_hop, strength, x):
        return predict_storkey(layers, w_hop, strength, x, infer_steps=infer_steps, eta_infer=eta_infer)

    @jax.jit
    def energy_vanilla(layers, x, y_oh):
        _, e_trace = infer_vanilla(x, y_oh, layers, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=True)
        return e_trace

    @jax.jit
    def energy_storkey(layers, w_hop, strength, x, y_oh):
        _, e_trace = infer_storkey(x, y_oh, layers, w_hop, strength, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=True)
        return e_trace

    return {
        "optimizer": optimizer,
        "train_vanilla": train_vanilla,
        "train_storkey": train_storkey,
        "predict_vanilla": pred_vanilla,
        "predict_storkey": pred_storkey,
        "energy_vanilla": energy_vanilla,
        "energy_storkey": energy_storkey,
    }


# ---------------------------------------------------------------------------
# Pack helpers
# ---------------------------------------------------------------------------

def pack_storkey(layers, w_hop, strength) -> Dict[str, Any]:
    return {"type": "storkey", "layers": layers, "hopfield": {"w": w_hop}, "strength": strength}


def pack_vanilla(layers) -> Dict[str, Any]:
    return {"type": "vanilla", "layers": layers}
