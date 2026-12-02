"""Metrics, robustness evaluation, and plotting."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data import add_gaussian_noise, iterate_batches, mask_pixels, one_hot
from src.storkey import retrieve, retrieval_cosine, hopfield_energy, prepare_weights


# ---------------------------------------------------------------------------
# Classification + PC metrics
# ---------------------------------------------------------------------------

def collect_predictions(
    model_type: str,
    params: Any,
    x: jnp.ndarray,
    y: jnp.ndarray,
    predict_fn,
    batch_size: int = 200,
    *,
    clamped_energy_fn=None,
    replace_layer: bool = False,
) -> Dict[str, Any]:
    """Run batched evaluation; return arrays and PC energy statistics.

    Classification uses free (eval) inference. Energy init/final/reduction use
    *label-clamped* inference when ``clamped_energy_fn`` is provided, because a
    feedforward-initialized free pass sits at the zero-error fixed point on a
    DAG and would report trivial E≈0.
    """
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []
    energy_init: List[float] = []
    energy_final: List[float] = []
    recon_mse: List[float] = []
    hop_energies: List[float] = []
    infer_times: List[float] = []
    conv_steps: List[float] = []

    y_oh_all = []
    process = psutil.Process()
    peak_rss = process.memory_info().rss

    h_idx = 2 if replace_layer else 3

    for xb, yb in iterate_batches(x, y, batch_size, shuffle=False):
        y_oh = one_hot(yb)
        t0 = time.perf_counter()
        logits, probs, zs, e_trace_free = predict_fn(params, xb)
        infer_times.append(time.perf_counter() - t0)
        peak_rss = max(peak_rss, process.memory_info().rss)

        if clamped_energy_fn is not None:
            e_trace = clamped_energy_fn(params, xb, y_oh)
        else:
            e_trace = e_trace_free

        e_np = np.asarray(e_trace)
        energy_init.append(float(e_np[0]))
        energy_final.append(float(e_np[-1]))
        # First step where |ΔE| < 1e-4 (or full length)
        deltas = np.abs(np.diff(e_np))
        if deltas.size and np.any(deltas < 1e-4):
            conv_steps.append(float(np.argmax(deltas < 1e-4) + 1))
        else:
            conv_steps.append(float(len(e_np)))

        preds = np.asarray(jnp.argmax(probs, axis=-1))
        all_preds.append(preds)
        all_probs.append(np.asarray(probs))
        all_logits.append(np.asarray(logits))
        y_oh_all.append(np.asarray(y_oh))

        layers = params["layers"] if isinstance(params, dict) else params
        z1 = zs[1]
        recon = jax.nn.sigmoid(z1 @ layers[0]["w"].T)
        recon_mse.append(float(jnp.mean((recon - xb) ** 2)))

        if model_type == "storkey":
            w = params["hopfield"]["w"]
            s = float(params["strength"])
            hop_energies.append(float(jnp.mean(hopfield_energy(zs[h_idx], w) * s)))

    y_true = np.asarray(y)
    y_pred = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)
    logits = np.concatenate(all_logits)
    y_oh = np.concatenate(y_oh_all)

    log_probs = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = log_probs - np.log(np.sum(np.exp(log_probs), axis=1, keepdims=True))
    ce = float(-np.mean(np.sum(y_oh * log_probs, axis=1)))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "cross_entropy": ce,
        "energy_init": float(np.mean(energy_init)),
        "energy_final": float(np.mean(energy_final)),
        "energy_reduction": float(np.mean(energy_init) - np.mean(energy_final)),
        "inference_convergence_steps": float(np.mean(conv_steps)),
        "reconstruction_mse": float(np.mean(recon_mse)),
        "inference_time_s": float(np.sum(infer_times)),
        "peak_rss_mb": peak_rss / (1024 ** 2),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }
    if model_type == "storkey":
        metrics["hopfield_energy"] = float(np.mean(hop_energies)) if hop_energies else float("nan")
    return metrics


def hopfield_retrieval_metrics(
    params: Dict[str, Any],
    x: jnp.ndarray,
    *,
    n_samples: int = 512,
    key: jax.Array,
    steps: int = 20,
    replace_layer: bool = False,
) -> Dict[str, float]:
    """Associative retrieval metrics specific to the Storkey model."""
    w = prepare_weights(params["hopfield"]["w"])
    strength = float(params["strength"])
    idx = jax.random.choice(key, x.shape[0], shape=(min(n_samples, x.shape[0]),), replace=False)
    probes = x[idx]
    # Project pixels into Hopfield space via Linear layers (no PC loop)
    z1 = jax.nn.sigmoid(probes @ params["layers"][0]["w"] + params["layers"][0]["b"])
    if replace_layer:
        # 784 → Linear(128) → StorkeyHopfield(128) → Linear(10)
        # layers[1] is the classifier (128→10), skip it; use z1 (128-d) directly
        z_hop = z1
    else:
        # 784 → Linear(256) → Linear(128) → StorkeyHopfield(128) → Linear(10)
        z2 = jax.nn.sigmoid(z1 @ params["layers"][1]["w"] + params["layers"][1]["b"])
        z_hop = z2
    retrieved, e_trace = retrieve(z_hop, w, strength=strength, steps=steps)
    cos = float(retrieval_cosine(z_hop, retrieved))
    # Convergence: first step where |ΔE| < 1e-4
    e = np.asarray(e_trace)
    deltas = np.abs(np.diff(e, prepend=e[0]))
    conv = int(np.argmax(deltas < 1e-4)) if np.any(deltas < 1e-4) else steps
    return {
        "retrieval_cosine": cos,
        "retrieval_energy_final": float(e[-1]),
        "retrieval_convergence_steps": float(conv),
        "hopfield_energy_trace": e,
    }


def robustness_eval(
    model_type: str,
    params: Any,
    x_test: jnp.ndarray,
    y_test: jnp.ndarray,
    predict_fn,
    key: jax.Array,
    *,
    noise_levels: Sequence[float] = (0.0, 0.1, 0.3, 0.5, 1.0),
    mask_levels: Sequence[float] = (0.0, 0.1, 0.3, 0.5),
    batch_size: int = 200,
    replace_layer: bool = False,
) -> Dict[str, Dict[float, Dict[str, float]]]:
    """Accuracy + reconstruction MSE under Gaussian noise and pixel masking."""
    results: Dict[str, Dict[float, Dict[str, float]]] = {"noise": {}, "mask": {}}
    keys = jax.random.split(key, len(noise_levels) + len(mask_levels))

    for i, std in enumerate(noise_levels):
        x_c = add_gaussian_noise(x_test, std, keys[i])
        m = collect_predictions(
            model_type, params, x_c, y_test, predict_fn, batch_size,
            replace_layer=replace_layer,
        )
        results["noise"][float(std)] = {
            "accuracy": m["accuracy"],
            "reconstruction_mse": m["reconstruction_mse"],
            "energy_final": m["energy_final"],
        }

    for j, frac in enumerate(mask_levels):
        x_c = mask_pixels(x_test, frac, keys[len(noise_levels) + j])
        m = collect_predictions(
            model_type, params, x_c, y_test, predict_fn, batch_size,
            replace_layer=replace_layer,
        )
        results["mask"][float(frac)] = {
            "accuracy": m["accuracy"],
            "reconstruction_mse": m["reconstruction_mse"],
            "energy_final": m["energy_final"],
        }
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_architecture_diagrams(out_dir: Path) -> None:
    """Save schematic diagrams for both architectures."""
    out_dir = _ensure_dir(out_dir)

    def _draw(ax, boxes, title, hopfield_idx=None):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 3)
        ax.axis("off")
        ax.set_title(title, fontsize=12, pad=8)
        for i, (label, color) in enumerate(boxes):
            x = 0.4 + i * 2.3
            rect = plt.Rectangle((x, 1.0), 1.8, 1.0, facecolor=color, edgecolor="#222", lw=1.2)
            ax.add_patch(rect)
            ax.text(x + 0.9, 1.5, label, ha="center", va="center", fontsize=8, color="#111")
            if i < len(boxes) - 1:
                ax.annotate(
                    "",
                    xy=(x + 2.1, 1.5),
                    xytext=(x + 1.8, 1.5),
                    arrowprops=dict(arrowstyle="->", color="#333"),
                )
        if hopfield_idx is not None:
            ax.text(
                0.4 + hopfield_idx * 2.3 + 0.9,
                0.55,
                "width-preserving\nStorkey memory",
                ha="center",
                va="top",
                fontsize=7,
                color="#8B1E1E",
            )

    fig, axes = plt.subplots(2, 1, figsize=(11, 5))
    vanilla_boxes = [
        ("pixels\n784", "#DCE6F2"),
        ("Linear\n256 σ", "#A8C5E2"),
        ("Linear\n128 σ", "#A8C5E2"),
        ("Linear\n10 softmax", "#7BA3C9"),
    ]
    storkey_boxes = [
        ("pixels\n784", "#DCE6F2"),
        ("Linear\n256 σ", "#A8C5E2"),
        ("Linear\n128 σ", "#A8C5E2"),
        ("Storkey\n128 tanh", "#E8A0A0"),
        ("Linear\n10 softmax", "#7BA3C9"),
    ]
    _draw(axes[0], vanilla_boxes, "Model A — Vanilla Predictive Coding")
    _draw(axes[1], storkey_boxes, "Model B — Storkey-Hopfield Predictive Coding", hopfield_idx=3)
    fig.tight_layout()
    fig.savefig(out_dir / "01_architecture_diagrams.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_curves(history: Dict[str, Any], out_dir: Path) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, color in [("vanilla", "#2C5F8A"), ("storkey", "#A33B3B")]:
        h = history[name]
        epochs = np.arange(1, len(h["train_acc"]) + 1)
        ax.plot(epochs, h["train_acc"], color=color, lw=2, label=f"{name} train")
        ax.plot(epochs, h["test_acc"], color=color, lw=2, ls="--", label=f"{name} test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training and Test Accuracy")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "02_accuracy_comparison.png", dpi=160)
    plt.close(fig)


def plot_loss_curves(history: Dict[str, Any], out_dir: Path) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, color in [("vanilla", "#2C5F8A"), ("storkey", "#A33B3B")]:
        h = history[name]
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(epochs, h["train_loss"], color=color, lw=2, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy / PC energy loss")
    ax.set_title("Training Loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "03_loss_curves.png", dpi=160)
    plt.close(fig)


def plot_energy_reduction(traces: Dict[str, np.ndarray], out_dir: Path) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, color in [("vanilla", "#2C5F8A"), ("storkey", "#A33B3B")]:
        t = traces[name]
        ax.plot(np.arange(1, len(t) + 1), t, color=color, lw=2, label=name)
    ax.set_xlabel("Inference step")
    ax.set_ylabel("Mean prediction energy")
    ax.set_title("Prediction Energy During Inference")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "04_energy_reduction.png", dpi=160)
    plt.close(fig)


def plot_hopfield_energy(trace: np.ndarray, out_dir: Path) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(np.arange(1, len(trace) + 1), trace, color="#A33B3B", lw=2)
    ax.set_xlabel("Retrieval step")
    ax.set_ylabel("Hopfield energy")
    ax.set_title("Hopfield Energy Convergence (Storkey model)")
    fig.tight_layout()
    fig.savefig(out_dir / "05_hopfield_energy.png", dpi=160)
    plt.close(fig)


def plot_noise_robustness(rob: Dict[str, Any], out_dir: Path) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, color in [("vanilla", "#2C5F8A"), ("storkey", "#A33B3B")]:
        levels = sorted(rob[name]["noise"].keys())
        accs = [rob[name]["noise"][lv]["accuracy"] for lv in levels]
        ax.plot(levels, accs, marker="o", color=color, lw=2, label=name)
    ax.set_xlabel("Gaussian noise σ")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy under Gaussian Noise")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "06_noise_robustness.png", dpi=160)
    plt.close(fig)


def plot_mask_robustness(rob: Dict[str, Any], out_dir: Path) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, color in [("vanilla", "#2C5F8A"), ("storkey", "#A33B3B")]:
        levels = sorted(rob[name]["mask"].keys())
        accs = [rob[name]["mask"][lv]["accuracy"] for lv in levels]
        ax.plot([lv * 100 for lv in levels], accs, marker="o", color=color, lw=2, label=name)
    ax.set_xlabel("Pixel mask fraction (%)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy under Random Pixel Masking")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "07_mask_robustness.png", dpi=160)
    plt.close(fig)


def plot_reconstructions(
    originals: np.ndarray,
    corrupted: np.ndarray,
    recons_v: np.ndarray,
    recons_s: np.ndarray,
    out_dir: Path,
    n: int = 8,
) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, axes = plt.subplots(4, n, figsize=(n * 1.2, 5))
    rows = [originals, corrupted, recons_v, recons_s]
    labels = ["Original", "Corrupted", "Vanilla recon", "Storkey recon"]
    for r, (row, label) in enumerate(zip(rows, labels)):
        for c in range(n):
            axes[r, c].imshow(row[c].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
            if c == 0:
                axes[r, c].set_ylabel(label, fontsize=8)
    fig.suptitle("Original / Corrupted / Reconstructed Fashion-MNIST", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "08_reconstructions.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrices(
    y_true_v: np.ndarray,
    y_pred_v: np.ndarray,
    y_true_s: np.ndarray,
    y_pred_s: np.ndarray,
    out_dir: Path,
) -> None:
    out_dir = _ensure_dir(out_dir)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, yt, yp, title in [
        (axes[0], y_true_v, y_pred_v, "Vanilla PC"),
        (axes[1], y_true_s, y_pred_s, "Storkey PC"),
    ]:
        cm = confusion_matrix(yt, yp)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "09_confusion_matrices.png", dpi=160)
    plt.close(fig)


def plot_timing(
    timing: Dict[str, Dict[str, float]],
    out_dir: Path,
) -> None:
    out_dir = _ensure_dir(out_dir)
    labels = ["train_s_per_epoch", "total_train_s", "eval_s"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    w = 0.35
    v = [timing["vanilla"][k] for k in labels]
    s = [timing["storkey"][k] for k in labels]
    ax.bar(x - w / 2, v, w, label="vanilla", color="#2C5F8A")
    ax.bar(x + w / 2, s, w, label="storkey", color="#A33B3B")
    ax.set_xticks(x)
    ax.set_xticklabels(["Train / epoch", "Total train", "Eval"], fontsize=9)
    ax.set_ylabel("Seconds")
    ax.set_title("Training and Inference Time")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "10_timing.png", dpi=160)
    plt.close(fig)
