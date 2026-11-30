"""Network parameter initialization for Vanilla PC and Storkey-Hopfield PC.

Architectures (both supervised classifiers on MNIST):

  Vanilla PC
    pixels(784) → Linear(256, σ) → Linear(128, σ) → Linear(10, softmax)

  Storkey-Hopfield PC
    pixels(784) → Linear(256, σ) → Linear(128, σ)
                → StorkeyHopfield(128) → Linear(10, softmax)

Design decision
---------------
Storkey Hopfield memory is *width-preserving* (square W ∈ R^{D×D}). It cannot
perform the 784→256 or 256→128 projections, so those remain Linear layers.
The Hopfield node is inserted *after* the 128-d representation as an
associative memory on that latent manifold — it does not replace a Linear
layer, it augments the hierarchy with attractor dynamics and Storkey updates.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp


LayerDims = Tuple[int, ...]

VANILLA_DIMS: LayerDims = (784, 256, 128, 10)
STORKEY_HIDDEN = 128
HOPFIELD_STRENGTH = 2.0
STORKEY_LR = 0.05


def xavier_uniform(
    key: jax.Array,
    in_dim: int,
    out_dim: int,
) -> jnp.ndarray:
    """Xavier/Glorot uniform initialization."""
    limit = jnp.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(
        key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=jnp.float32
    )


def init_linear(
    key: jax.Array,
    in_dim: int,
    out_dim: int,
) -> Dict[str, jnp.ndarray]:
    k_w, k_b = jax.random.split(key)
    return {
        "w": xavier_uniform(k_w, in_dim, out_dim),
        "b": jnp.zeros((out_dim,), dtype=jnp.float32),
    }


def init_vanilla_params(key: jax.Array, dims: LayerDims = VANILLA_DIMS) -> Dict[str, Any]:
    """Initialize Linear stack parameters for Vanilla PC."""
    keys = jax.random.split(key, len(dims) - 1)
    layers = []
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(init_linear(keys[i], d_in, d_out))
    return {"type": "vanilla", "layers": layers, "dims": dims}


def init_storkey_params(
    key: jax.Array,
    *,
    dims: LayerDims = VANILLA_DIMS,
    hopfield_dim: int = STORKEY_HIDDEN,
    strength: float = HOPFIELD_STRENGTH,
    replace_layer: bool = False,
) -> Dict[str, Any]:
    """Initialize Linear projections + square Storkey memory at hopfield_dim.

    Layer layout (indices into params['layers']):

    Default (augment — Hopfield is an EXTRA node):
      0: Linear 784 → 256
      1: Linear 256 → 128
      2: Linear 128 → 10   (classifier; Hopfield sits between layer 1 and 2)
    Plus params['hopfield']['w']: (128, 128) Storkey matrix.

    replace_layer=True (Hopfield REPLACES the middle Linear):
      0: Linear 784 → 128
      1: Linear 128 → 10   (classifier; Hopfield sits between layer 0 and 1)
    Plus params['hopfield']['w']: (128, 128) Storkey matrix.
    """
    if replace_layer:
        # 784 → Linear(hopfield_dim) → StorkeyHopfield(hopfield_dim) → Linear(dims[3])
        # layers[0] projects to hopfield_dim (not dims[1]); layers[1] is classifier
        if hopfield_dim != dims[-2]:
            raise ValueError(
                f"With replace_layer=True, hopfield_dim ({hopfield_dim}) must match "
                f"last hidden width {dims[-2]} ({dims[-2]})"
            )
        k1, k2, k_h = jax.random.split(key, 3)
        layers = [
            init_linear(k1, dims[0], hopfield_dim),   # 784 → 128
            init_linear(k2, hopfield_dim, dims[3]),   # 128 → 10
        ]
    else:
        if dims[-2] != hopfield_dim:
            raise ValueError(
                f"Hopfield dim {hopfield_dim} must match last hidden width {dims[-2]}"
            )
        k1, k2, k3, k_h = jax.random.split(key, 4)
        layers = [
            init_linear(k1, dims[0], dims[1]),
            init_linear(k2, dims[1], dims[2]),
            init_linear(k3, dims[2], dims[3]),
        ]
    # Xavier on square W, then symmetrize
    w_h = xavier_uniform(k_h, hopfield_dim, hopfield_dim)
    w_h = 0.5 * (w_h + w_h.T)
    return {
        "type": "storkey",
        "layers": layers,
        "hopfield": {"w": w_h},
        "strength": jnp.asarray(strength, dtype=jnp.float32),
        "dims": dims,
        "replace_layer": replace_layer,
    }


def linear_params_only(params: Dict[str, Any]) -> List[Dict[str, jnp.ndarray]]:
    """Return the Optax-trainable Linear parameter list (excludes Hopfield W)."""
    return params["layers"]


def tree_replace_layers(
    params: Dict[str, Any],
    layers: List[Dict[str, jnp.ndarray]],
) -> Dict[str, Any]:
    """Return a copy of params with updated Linear layers."""
    out = dict(params)
    out["layers"] = layers
    return out


def num_linear_params(params: Dict[str, Any]) -> int:
    total = 0
    for layer in params["layers"]:
        total += int(layer["w"].size) + int(layer["b"].size)
    return total


def architecture_description(model_type: str) -> str:
    if model_type == "vanilla":
        return (
            "pixels(784) → Linear(256, σ) → Linear(128, σ) → Linear(10, softmax+CE)"
        )
    if model_type == "storkey":
        return (
            "pixels(784) → Linear(256, σ) → Linear(128, σ) "
            "→ StorkeyHopfield(128, tanh, s=2) → Linear(10, softmax+CE)"
        )
    raise ValueError(f"Unknown model type: {model_type}")
