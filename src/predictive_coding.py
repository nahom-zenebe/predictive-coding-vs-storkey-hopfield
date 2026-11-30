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
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import optax

from src.models import STORKEY_LR
from src.storkey import (
    hopfield_energy,
    hopfield_prediction,
    prepare_weights,
    storkey_update,
)


def _hopfield_latent_idx(replace_layer: bool) -> int:
    """Index of the Hopfield latent in the zs tuple."""
    return 2 if replace_layer else 3


def _classifier_layer_idx(replace_layer: bool) -> int:
    """Index of the classifier Linear layer in the layers list."""
    return 1 if replace_layer else 2


def sigmoid(x: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.sigmoid(x)


def softmax(x: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.softmax(x, axis=-1)


def gaussian_energy(z: jnp.ndarray, mu: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * jnp.sum((z - mu) ** 2, axis=-1)


def cross_entropy_energy(target: jnp.ndarray, logits: jnp.ndarray) -> jnp.ndarray:
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.sum(target * log_probs, axis=-1)


def predict_linear(
    z_prev: jnp.ndarray,
    layer: Dict[str, jnp.ndarray],
    *,
    activation: str,
) -> jnp.ndarray:
    pre = z_prev @ layer["w"] + layer["b"]
    if activation == "sigmoid":
        return sigmoid(pre)
    if activation == "softmax":
        return softmax(pre)
    if activation == "linear":
        return pre
    raise ValueError(activation)


def vanilla_energy(
    zs: Tuple[jnp.ndarray, ...],
    layers: List[Dict[str, jnp.ndarray]],
    y_onehot: Optional[jnp.ndarray],
    *,
    output_clamped: bool,
) -> jnp.ndarray:
    mu1 = predict_linear(zs[0], layers[0], activation="sigmoid")
    mu2 = predict_linear(zs[1], layers[1], activation="sigmoid")
    logits = zs[2] @ layers[2]["w"] + layers[2]["b"]
    e1 = gaussian_energy(zs[1], mu1)
    e2 = gaussian_energy(zs[2], mu2)
    if output_clamped:
        e3 = cross_entropy_energy(y_onehot, logits)
    else:
        e3 = gaussian_energy(zs[3], softmax(logits))
    return e1 + e2 + e3


def storkey_energy(
    zs: Tuple[jnp.ndarray, ...],
    layers: List[Dict[str, jnp.ndarray]],
    w_hop: jnp.ndarray,
    strength: jnp.ndarray,
    y_onehot: Optional[jnp.ndarray],
    *,
    output_clamped: bool,
    replace_layer: bool = False,
) -> jnp.ndarray:
    mu1 = predict_linear(zs[0], layers[0], activation="sigmoid")
    e1 = gaussian_energy(zs[1], mu1)
    if replace_layer:
        # 784 → Linear(128) → StorkeyHopfield(128) → Linear(10)
        # zs = (x, z1, z_h, z_out); hopfield latent is zs[2], probe is zs[1]
        z_h_idx = _hopfield_latent_idx(replace_layer)
        clf_idx = _classifier_layer_idx(replace_layer)
        mu_h = hopfield_prediction(zs[1], w_hop, strength)
        logits = zs[z_h_idx] @ layers[clf_idx]["w"] + layers[clf_idx]["b"]
        e_pc_h = gaussian_energy(zs[z_h_idx], mu_h)
        e_hop = strength * hopfield_energy(zs[z_h_idx], w_hop)
    else:
        # 784 → Linear(256) → Linear(128) → StorkeyHopfield(128) → Linear(10)
        # zs = (x, z1, z2, z_h, z_out); hopfield latent is zs[3], probe is zs[2]
        mu2 = predict_linear(zs[1], layers[1], activation="sigmoid")
        z_h_idx = _hopfield_latent_idx(replace_layer)
        clf_idx = _classifier_layer_idx(replace_layer)
        mu_h = hopfield_prediction(zs[2], w_hop, strength)
        logits = zs[z_h_idx] @ layers[clf_idx]["w"] + layers[clf_idx]["b"]
        e2 = gaussian_energy(zs[2], mu2)
        e_pc_h = gaussian_energy(zs[z_h_idx], mu_h)
        e_hop = strength * hopfield_energy(zs[z_h_idx], w_hop)
    if output_clamped:
        e_out = cross_entropy_energy(y_onehot, logits)
    else:
        e_out = gaussian_energy(zs[-1], softmax(logits))
    if replace_layer:
        return e1 + e_pc_h + e_hop + e_out
    return e1 + e2 + e_pc_h + e_hop + e_out


def _init_vanilla_states(
    x: jnp.ndarray,
    y_onehot: Optional[jnp.ndarray],
    layers: List[Dict[str, jnp.ndarray]],
    *,
    output_clamped: bool,
) -> Tuple[jnp.ndarray, ...]:
    z1 = predict_linear(x, layers[0], activation="sigmoid")
    z2 = predict_linear(z1, layers[1], activation="sigmoid")
    z3 = y_onehot if output_clamped else softmax(z2 @ layers[2]["w"] + layers[2]["b"])
    return (x, z1, z2, z3)


def _init_storkey_states(
    x: jnp.ndarray,
    y_onehot: Optional[jnp.ndarray],
    layers: List[Dict[str, jnp.ndarray]],
    w_hop: jnp.ndarray,
    strength: jnp.ndarray,
    *,
    output_clamped: bool,
    replace_layer: bool = False,
) -> Tuple[jnp.ndarray, ...]:
    z1 = predict_linear(x, layers[0], activation="sigmoid")
    if replace_layer:
        # 784 → Linear(128) → StorkeyHopfield(128) → Linear(10)
        # zs = (x, z1, z_h, z_out)
        z_h = hopfield_prediction(z1, w_hop, strength)
        z_out = (
            y_onehot
            if output_clamped
            else softmax(z_h @ layers[1]["w"] + layers[1]["b"])
        )
        return (x, z1, z_h, z_out)
    # 784 → Linear(256) → Linear(128) → StorkeyHopfield(128) → Linear(10)
    # zs = (x, z1, z2, z_h, z_out)
    z2 = predict_linear(z1, layers[1], activation="sigmoid")
    z_h = hopfield_prediction(z2, w_hop, strength)
    z_out = (
        y_onehot
        if output_clamped
        else softmax(z_h @ layers[2]["w"] + layers[2]["b"])
    )
    return (x, z1, z2, z_h, z_out)


def infer_vanilla(
    x: jnp.ndarray,
    y_onehot: Optional[jnp.ndarray],
    layers: List[Dict[str, jnp.ndarray]],
    *,
    infer_steps: int = 20,
    eta_infer: float = 0.05,
    output_clamped: bool = True,
) -> Tuple[Tuple[jnp.ndarray, ...], jnp.ndarray]:
    zs0 = _init_vanilla_states(x, y_onehot, layers, output_clamped=output_clamped)

    def energy_of(z1, z2, z3):
        return jnp.mean(
            vanilla_energy((x, z1, z2, z3), layers, y_onehot, output_clamped=output_clamped)
        )

    def step(carry, _):
        z1, z2, z3 = carry
        if output_clamped:
            e, (g1, g2) = jax.value_and_grad(energy_of, argnums=(0, 1))(z1, z2, z3)
            z1 = z1 - eta_infer * g1
            z2 = z2 - eta_infer * g2
        else:
            e, (g1, g2, g3) = jax.value_and_grad(energy_of, argnums=(0, 1, 2))(z1, z2, z3)
            z1 = z1 - eta_infer * g1
            z2 = z2 - eta_infer * g2
            z3 = z3 - eta_infer * g3
        return (z1, z2, z3), e

    (z1, z2, z3), energy_trace = jax.lax.scan(
        step, (zs0[1], zs0[2], zs0[3]), None, length=infer_steps
    )
    return (x, z1, z2, z3), energy_trace


def infer_storkey(
    x: jnp.ndarray,
    y_onehot: Optional[jnp.ndarray],
    layers: List[Dict[str, jnp.ndarray]],
    w_hop: jnp.ndarray,
    strength: jnp.ndarray,
    *,
    infer_steps: int = 20,
    eta_infer: float = 0.05,
    output_clamped: bool = True,
    replace_layer: bool = False,
) -> Tuple[Tuple[jnp.ndarray, ...], jnp.ndarray]:
    zs0 = _init_storkey_states(
        x, y_onehot, layers, w_hop, strength, output_clamped=output_clamped,
        replace_layer=replace_layer,
    )

    if replace_layer:
        # 784 → Linear(128) → StorkeyHopfield(128) → Linear(10)
        # zs = (x, z1, z_h, z_out); scan over (z1, z_h, z_out)

        def energy_of(z1, zh, zout):
            return jnp.mean(
                storkey_energy(
                    (x, z1, zh, zout),
                    layers,
                    w_hop,
                    strength,
                    y_onehot,
                    output_clamped=output_clamped,
                    replace_layer=True,
                )
            )

        def step(carry, _):
            z1, zh, zout = carry
            if output_clamped:
                e, (g1, gh) = jax.value_and_grad(energy_of, argnums=(0, 1))(
                    z1, zh, zout
                )
                z1 = z1 - eta_infer * g1
                zh = zh - eta_infer * gh
            else:
                e, (g1, gh, go) = jax.value_and_grad(energy_of, argnums=(0, 1, 2))(
                    z1, zh, zout
                )
                z1 = z1 - eta_infer * g1
                zh = zh - eta_infer * gh
                zout = zout - eta_infer * go
            return (z1, zh, zout), e

        (z1, zh, zout), energy_trace = jax.lax.scan(
            step, (zs0[1], zs0[2], zs0[3]), None, length=infer_steps
        )
        return (x, z1, zh, zout), energy_trace

    # 784 → Linear(256) → Linear(128) → StorkeyHopfield(128) → Linear(10)
    # zs = (x, z1, z2, z_h, z_out); scan over (z1, z2, z_h, z_out)

    def energy_of(z1, z2, zh, zout):
        return jnp.mean(
            storkey_energy(
                (x, z1, z2, zh, zout),
                layers,
                w_hop,
                strength,
                y_onehot,
                output_clamped=output_clamped,
                replace_layer=False,
            )
        )

    def step(carry, _):
        z1, z2, zh, zout = carry
        if output_clamped:
            e, (g1, g2, gh) = jax.value_and_grad(energy_of, argnums=(0, 1, 2))(
                z1, z2, zh, zout
            )
            z1 = z1 - eta_infer * g1
            z2 = z2 - eta_infer * g2
            zh = zh - eta_infer * gh
        else:
            e, (g1, g2, gh, go) = jax.value_and_grad(energy_of, argnums=(0, 1, 2, 3))(
                z1, z2, zh, zout
            )
            z1 = z1 - eta_infer * g1
            z2 = z2 - eta_infer * g2
            zh = zh - eta_infer * gh
            zout = zout - eta_infer * go
        return (z1, z2, zh, zout), e

    (z1, z2, zh, zout), energy_trace = jax.lax.scan(
        step, (zs0[1], zs0[2], zs0[3], zs0[4]), None, length=infer_steps
    )
    return (x, z1, z2, zh, zout), energy_trace


def vanilla_weight_loss(layers, zs, y_onehot):
    return jnp.mean(vanilla_energy(zs, layers, y_onehot, output_clamped=True))


def storkey_weight_loss(layers, zs, w_hop, strength, y_onehot, replace_layer: bool = False):
    w_const = jax.lax.stop_gradient(w_hop)
    return jnp.mean(
        storkey_energy(zs, layers, w_const, strength, y_onehot, output_clamped=True, replace_layer=replace_layer)
    )


def make_optimizer(lr: float = 1e-3, weight_decay: float = 0.1):
    return optax.adamw(learning_rate=lr, weight_decay=weight_decay)


def train_step_vanilla(
    layers: List[Dict[str, jnp.ndarray]],
    opt_state: optax.OptState,
    x: jnp.ndarray,
    y_onehot: jnp.ndarray,
    optimizer: optax.GradientTransformation,
    *,
    infer_steps: int,
    eta_infer: float,
):
    zs, e_trace = infer_vanilla(
        x, y_onehot, layers, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=True
    )
    loss, grads = jax.value_and_grad(vanilla_weight_loss)(layers, zs, y_onehot)
    updates, opt_state = optimizer.update(grads, opt_state, layers)
    layers = optax.apply_updates(layers, updates)
    logits = zs[2] @ layers[2]["w"] + layers[2]["b"]
    preds = jnp.argmax(softmax(logits), axis=-1)
    targets = jnp.argmax(y_onehot, axis=-1)
    acc = jnp.mean((preds == targets).astype(jnp.float32))
    metrics = {
        "loss": loss,
        "acc": acc,
        "energy_init": e_trace[0],
        "energy_final": e_trace[-1],
        "energy_reduction": e_trace[0] - e_trace[-1],
    }
    return layers, opt_state, metrics


def train_step_storkey(
    layers: List[Dict[str, jnp.ndarray]],
    w_hop: jnp.ndarray,
    strength: jnp.ndarray,
    opt_state: optax.OptState,
    x: jnp.ndarray,
    y_onehot: jnp.ndarray,
    optimizer: optax.GradientTransformation,
    *,
    infer_steps: int,
    eta_infer: float,
    storkey_lr: float,
    lr: float = 1e-3,
    w_weight_decay: float = 0.0,
    replace_layer: bool = False,
):
    zs, e_trace = infer_storkey(
        x,
        y_onehot,
        layers,
        w_hop,
        strength,
        infer_steps=infer_steps,
        eta_infer=eta_infer,
        output_clamped=True,
        replace_layer=replace_layer,
    )

    def loss_fn(lyrs):
        return storkey_weight_loss(lyrs, zs, w_hop, strength, y_onehot, replace_layer=replace_layer)

    loss, grads = jax.value_and_grad(loss_fn)(layers)
    updates, opt_state = optimizer.update(grads, opt_state, layers)
    layers = optax.apply_updates(layers, updates)

    h_idx = _hopfield_latent_idx(replace_layer)
    clf_idx = _classifier_layer_idx(replace_layer)
    w_new = storkey_update(w_hop, zs[h_idx], learning_rate=storkey_lr)

    if w_weight_decay > 0.0:
        w_new = w_new * (1.0 - lr * w_weight_decay)

    _EPS = 1e-6
    eigvals_clip, eigvecs_clip = jnp.linalg.eigh(w_new)
    in_degenerate = (eigvals_clip > _EPS) & (eigvals_clip < 1.0 - _EPS)
    eigvals_clip = jnp.where(in_degenerate, 1.0, eigvals_clip)
    w_new = (eigvecs_clip * eigvals_clip) @ eigvecs_clip.T
    w_new = prepare_weights(w_new)

    eigvals = jnp.linalg.eigvalsh(w_new)
    w_norm = jnp.linalg.norm(w_new)
    w_eig_min = jnp.min(eigvals)
    w_eig_max = jnp.max(eigvals)

    w_eig_degenerate_frac = jnp.mean((eigvals > _EPS) & (eigvals < 1.0 - _EPS))
    zs3 = zs[h_idx]
    zs3_var = jnp.var(zs3)

    logits = zs[h_idx] @ layers[clf_idx]["w"] + layers[clf_idx]["b"]
    preds = jnp.argmax(softmax(logits), axis=-1)
    targets = jnp.argmax(y_onehot, axis=-1)
    acc = jnp.mean((preds == targets).astype(jnp.float32))
    hop_e = jnp.mean(hopfield_energy(zs[h_idx], w_new) * strength)
    metrics = {
        "loss": loss,
        "acc": acc,
        "energy_init": e_trace[0],
        "energy_final": e_trace[-1],
        "energy_reduction": e_trace[0] - e_trace[-1],
        "hopfield_energy": hop_e,
        "w_norm": w_norm,
        "w_eig_min": w_eig_min,
        "w_eig_max": w_eig_max,
        "w_eig_degenerate_frac": w_eig_degenerate_frac,
        "zs3_var": zs3_var,
    }
    return layers, w_new, opt_state, metrics


def predict_vanilla(layers, x, *, infer_steps: int, eta_infer: float):
    zs, e_trace = infer_vanilla(
        x, None, layers, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=False
    )
    logits = zs[2] @ layers[2]["w"] + layers[2]["b"]
    return logits, softmax(logits), zs, e_trace


def predict_storkey(layers, w_hop, strength, x, *, infer_steps: int, eta_infer: float, replace_layer: bool = False):
    zs, e_trace = infer_storkey(
        x,
        None,
        layers,
        w_hop,
        strength,
        infer_steps=infer_steps,
        eta_infer=eta_infer,
        output_clamped=False,
        replace_layer=replace_layer,
    )
    h_idx = _hopfield_latent_idx(replace_layer)
    clf_idx = _classifier_layer_idx(replace_layer)
    logits = zs[h_idx] @ layers[clf_idx]["w"] + layers[clf_idx]["b"]
    return logits, softmax(logits), zs, e_trace


def build_jitted(
    infer_steps: int,
    eta_infer: float,
    storkey_lr: float = STORKEY_LR,
    lr: float = 1e-3,
    weight_decay: float = 0.1,
    w_weight_decay: float = 0.0,
    replace_layer: bool = False,
):
    """JIT-compiled train/predict closures for a fixed inference schedule."""
    optimizer = make_optimizer(lr=lr, weight_decay=weight_decay)

    @jax.jit
    def train_vanilla(layers, opt_state, x, y):
        return train_step_vanilla(
            layers, opt_state, x, y, optimizer, infer_steps=infer_steps, eta_infer=eta_infer
        )

    @jax.jit
    def train_storkey(layers, w_hop, strength, opt_state, x, y):
        return train_step_storkey(
            layers,
            w_hop,
            strength,
            opt_state,
            x,
            y,
            optimizer,
            infer_steps=infer_steps,
            eta_infer=eta_infer,
            storkey_lr=storkey_lr,
            lr=lr,
            w_weight_decay=w_weight_decay,
            replace_layer=replace_layer,
        )

    @jax.jit
    def pred_vanilla(layers, x):
        return predict_vanilla(layers, x, infer_steps=infer_steps, eta_infer=eta_infer)

    @jax.jit
    def pred_storkey(layers, w_hop, strength, x):
        return predict_storkey(
            layers, w_hop, strength, x, infer_steps=infer_steps, eta_infer=eta_infer,
            replace_layer=replace_layer,
        )

    @jax.jit
    def energy_vanilla(layers, x, y_oh):
        _, e_trace = infer_vanilla(
            x, y_oh, layers, infer_steps=infer_steps, eta_infer=eta_infer, output_clamped=True
        )
        return e_trace

    @jax.jit
    def energy_storkey(layers, w_hop, strength, x, y_oh):
        _, e_trace = infer_storkey(
            x,
            y_oh,
            layers,
            w_hop,
            strength,
            infer_steps=infer_steps,
            eta_infer=eta_infer,
            output_clamped=True,
            replace_layer=replace_layer,
        )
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


def pack_storkey(layers, w_hop, strength) -> Dict[str, Any]:
    return {
        "type": "storkey",
        "layers": layers,
        "hopfield": {"w": w_hop},
        "strength": strength,
    }


def pack_vanilla(layers) -> Dict[str, Any]:
    return {"type": "vanilla", "layers": layers}
