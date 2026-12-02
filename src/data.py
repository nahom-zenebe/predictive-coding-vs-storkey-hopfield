"""Fashion-MNIST loading, batching, and corruption utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from torchvision import datasets


@dataclass(frozen=True)
class FashionMnistArrays:
    x_train: jnp.ndarray
    y_train: jnp.ndarray
    x_test: jnp.ndarray
    y_test: jnp.ndarray


def _to_flat_float(images: np.ndarray) -> np.ndarray:
    """Convert uint8 NHWC/NCHW images to float32 flat vectors in [0, 1]."""
    arr = images.astype(np.float32) / 255.0
    return arr.reshape(arr.shape[0], -1)


def load_fashion_mnist(root: Optional[str] = None) -> FashionMnistArrays:
    """Load Fashion-MNIST via torchvision and return JAX arrays."""
    data_root = root or str(Path(__file__).resolve().parents[1] / "data")
    train = datasets.FashionMNIST(data_root, train=True, download=True)
    test = datasets.FashionMNIST(data_root, train=False, download=True)

    x_train = jnp.asarray(_to_flat_float(train.data.numpy()))
    y_train = jnp.asarray(train.targets.numpy().astype(np.int32))
    x_test = jnp.asarray(_to_flat_float(test.data.numpy()))
    y_test = jnp.asarray(test.targets.numpy().astype(np.int32))
    return FashionMnistArrays(x_train, y_train, x_test, y_test)


def one_hot(labels: jnp.ndarray, num_classes: int = 10) -> jnp.ndarray:
    return jax.nn.one_hot(labels, num_classes, dtype=jnp.float32)


def iterate_batches(
    x: jnp.ndarray,
    y: jnp.ndarray,
    batch_size: int,
    *,
    shuffle: bool = False,
    key: Optional[jax.Array] = None,
) -> Iterator[Tuple[jnp.ndarray, jnp.ndarray]]:
    """Yield (x_batch, y_batch) covering the dataset once."""
    n = int(x.shape[0])
    indices = np.arange(n)
    if shuffle:
        if key is None:
            raise ValueError("shuffle=True requires a JAX PRNG key")
        indices = np.asarray(jax.random.permutation(key, n))

    for start in range(0, n, batch_size):
        idx = indices[start : start + batch_size]
        if idx.size == 0:
            continue
        yield x[idx], y[idx]


def add_gaussian_noise(
    x: jnp.ndarray,
    std: float,
    key: jax.Array,
) -> jnp.ndarray:
    """Corrupt images with N(0, std^2) noise and clip to [0, 1]."""
    if std <= 0.0:
        return x
    noise = jax.random.normal(key, x.shape, dtype=x.dtype) * std
    return jnp.clip(x + noise, 0.0, 1.0)


def mask_pixels(
    x: jnp.ndarray,
    mask_frac: float,
    key: jax.Array,
) -> jnp.ndarray:
    """Zero a random fraction of pixels per sample."""
    if mask_frac <= 0.0:
        return x
    keep = jax.random.bernoulli(key, 1.0 - mask_frac, x.shape)
    return x * keep.astype(x.dtype)
