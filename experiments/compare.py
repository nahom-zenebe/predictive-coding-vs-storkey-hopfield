"""Compare Vanilla PC vs Storkey-Hopfield PC on MNIST.

Usage
-----
  # Full study (3 seeds, 20 epochs):
  python -m experiments.compare

  # Fast smoke run:
  python -m experiments.compare --quick
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np

# Allow `python -m experiments.compare` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    add_gaussian_noise,
    iterate_batches,
    load_mnist,
    one_hot,
)
from src.evaluation import (  # noqa: E402
    collect_predictions,
    hopfield_retrieval_metrics,
    plot_architecture_diagrams,
    plot_accuracy_curves,
    plot_confusion_matrices,
    plot_energy_reduction,
    plot_hopfield_energy,
    plot_loss_curves,
    plot_mask_robustness,
    plot_noise_robustness,
    plot_reconstructions,
    plot_timing,
    robustness_eval,
)
from src.models import (  # noqa: E402
    HOPFIELD_STRENGTH,
    STORKEY_LR,
    architecture_description,
    init_storkey_params,
    init_vanilla_params,
)
from src.predictive_coding import build_jitted, pack_storkey, pack_vanilla  # noqa: E402


DEFAULT_SEEDS = (0, 1, 2)


def parse_args():
    p = argparse.ArgumentParser(description="Vanilla PC vs Storkey-Hopfield PC")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--infer-steps", type=int, default=20)
    p.add_argument("--eta-infer", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--hopfield-strength", type=float, default=HOPFIELD_STRENGTH)
    p.add_argument(
        "--sweep-strengths",
        type=float,
        nargs="+",
        help="If set, run a sweep over these hopfield-strength values (overrides --hopfield-strength).",
    )
    p.add_argument("--storkey-lr", type=float, default=STORKEY_LR)
    p.add_argument(
        "--w-weight-decay",
        type=float,
        default=1e-2,
        help="AdamW-style weight decay applied to the Storkey memory matrix W (default: 1e-2).",
    )
    p.add_argument(
        "--storkey-replace-layer",
        action="store_true",
        help="StorkeyHopfield REPLACES the middle Linear layer (784→Linear(128)→StorkeyHopfield(128)→Linear(10)) "
        "instead of being an extra node (784→Linear(256)→Linear(128)→StorkeyHopfield(128)→Linear(10)).",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--quick", action="store_true", help="Tiny subset for smoke tests")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "results"))
    return p.parse_args()


def _subset(data, n_train: int, n_test: int):
    return (
        data.x_train[:n_train],
        data.y_train[:n_train],
        data.x_test[:n_test],
        data.y_test[:n_test],
    )


def train_vanilla(fns, layers, x_train, y_train, epochs, batch_size, seed):
    opt = fns["optimizer"]
    opt_state = opt.init(layers)
    history = {"train_acc": [], "train_loss": [], "epoch_time": []}
    key = jax.random.PRNGKey(seed)

    for epoch in range(epochs):
        key, sk = jax.random.split(key)
        t0 = time.perf_counter()
        accs, losses = [], []
        for xb, yb in iterate_batches(x_train, y_train, batch_size, shuffle=True, key=sk):
            y_oh = one_hot(yb)
            layers, opt_state, m = fns["train_vanilla"](layers, opt_state, xb, y_oh)
            accs.append(float(m["acc"]))
            losses.append(float(m["loss"]))
        history["train_acc"].append(float(np.mean(accs)))
        history["train_loss"].append(float(np.mean(losses)))
        history["epoch_time"].append(time.perf_counter() - t0)
        print(
            f"  [vanilla] epoch {epoch+1:02d}/{epochs} "
            f"acc={history['train_acc'][-1]:.4f} loss={history['train_loss'][-1]:.4f} "
            f"({history['epoch_time'][-1]:.1f}s)"
        )
    return layers, history


def train_storkey(fns, layers, w_hop, strength, x_train, y_train, epochs, batch_size, seed, lr, w_weight_decay):
    opt = fns["optimizer"]
    opt_state = opt.init(layers)
    history = {
        "train_acc": [],
        "train_loss": [],
        "epoch_time": [],
        "hopfield_energy": [],
        "w_norm": [],
        "w_eig_min": [],
        "w_eig_max": [],
        "w_eig_degenerate_frac": [],
        "zs3_var": [],
    }
    key = jax.random.PRNGKey(seed + 10_000)

    for epoch in range(epochs):
        key, sk = jax.random.split(key)
        t0 = time.perf_counter()
        accs, losses, hops = [], [], []
        w_norms, eig_mins, eig_maxs, deg_fracs, zs3_vars = [], [], [], [], []
        for xb, yb in iterate_batches(x_train, y_train, batch_size, shuffle=True, key=sk):
            y_oh = one_hot(yb)
            layers, w_hop, opt_state, m = fns["train_storkey"](
                layers, w_hop, strength, opt_state, xb, y_oh
            )
            accs.append(float(m["acc"]))
            losses.append(float(m["loss"]))
            hops.append(float(m["hopfield_energy"]))
            w_norms.append(float(m["w_norm"]))
            eig_mins.append(float(m["w_eig_min"]))
            eig_maxs.append(float(m["w_eig_max"]))
            deg_fracs.append(float(m["w_eig_degenerate_frac"]))
            zs3_vars.append(float(m["zs3_var"]))
        history["train_acc"].append(float(np.mean(accs)))
        history["train_loss"].append(float(np.mean(losses)))
        history["hopfield_energy"].append(float(np.mean(hops)))
        history["w_norm"].append(float(np.mean(w_norms)))
        history["w_eig_min"].append(float(np.mean(eig_mins)))
        history["w_eig_max"].append(float(np.mean(eig_maxs)))
        history["w_eig_degenerate_frac"].append(float(np.mean(deg_fracs)))
        history["zs3_var"].append(float(np.mean(zs3_vars)))
        history["epoch_time"].append(time.perf_counter() - t0)
        print(
            f"  [storkey] epoch {epoch+1:02d}/{epochs} "
            f"acc={history['train_acc'][-1]:.4f} loss={history['train_loss'][-1]:.4f} "
            f"E_hop={history['hopfield_energy'][-1]:.4f} "
            f"({history['epoch_time'][-1]:.1f}s)"
        )
    return layers, w_hop, history


def eval_model(model_type, params, x, y, predict_fn, batch_size, clamped_energy_fn=None, replace_layer=False):
    return collect_predictions(
        model_type,
        params,
        x,
        y,
        predict_fn,
        batch_size,
        clamped_energy_fn=clamped_energy_fn,
        replace_layer=replace_layer,
    )


def run_seed(args, seed, x_train, y_train, x_test, y_test, fns) -> Dict[str, Any]:
    print(f"\n=== Seed {seed} ===")
    key = jax.random.PRNGKey(seed)
    k_v, k_s = jax.random.split(key)

    # --- Vanilla ---
    v_params = init_vanilla_params(k_v)
    t0 = time.perf_counter()
    v_layers, v_hist = train_vanilla(
        fns, v_params["layers"], x_train, y_train, args.epochs, args.batch_size, seed
    )
    v_train_time = time.perf_counter() - t0
    v_pack = pack_vanilla(v_layers)

    def pred_v(params, xb):
        return fns["predict_vanilla"](params["layers"], xb)

    def energy_v(params, xb, y_oh):
        return fns["energy_vanilla"](params["layers"], xb, y_oh)

    t0 = time.perf_counter()
    # Full metric suite on test; train accuracy taken from last training epoch
    v_test_m = eval_model(
        "vanilla", v_pack, x_test, y_test, pred_v, args.batch_size, energy_v
    )
    v_train_m = {
        "accuracy": v_hist["train_acc"][-1],
        "cross_entropy": v_hist["train_loss"][-1],
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        "energy_init": float("nan"),
        "energy_final": float("nan"),
        "energy_reduction": float("nan"),
        "reconstruction_mse": float("nan"),
        "inference_time_s": float("nan"),
        "peak_rss_mb": v_test_m["peak_rss_mb"],
    }
    v_eval_time = time.perf_counter() - t0
    v_hist["test_acc"] = [v_test_m["accuracy"]] * args.epochs

    y_batch = one_hot(y_test[: args.batch_size])
    v_etrace = np.asarray(energy_v(v_pack, x_test[: args.batch_size], y_batch))

    # --- Storkey ---
    s_params = init_storkey_params(k_s, strength=args.hopfield_strength, replace_layer=args.storkey_replace_layer)
    strength = s_params["strength"]
    t0 = time.perf_counter()
    s_layers, w_hop, s_hist = train_storkey(
        fns,
        s_params["layers"],
        s_params["hopfield"]["w"],
        strength,
        x_train,
        y_train,
        args.epochs,
        args.batch_size,
        seed,
        lr=args.lr,
        w_weight_decay=args.w_weight_decay,
    )
    s_train_time = time.perf_counter() - t0
    s_pack = pack_storkey(s_layers, w_hop, strength)

    # --- Post-training diagnostic: full W spectrum --------------------------
    _EPS = 1e-6
    eigvals = np.asarray(jnp.linalg.eigvalsh(w_hop))
    degenerate = eigvals[(eigvals > _EPS) & (eigvals < 1.0 - _EPS)]
    def pred_s(params, xb):
        return fns["predict_storkey"](
            params["layers"], params["hopfield"]["w"], params["strength"], xb
        )

    def energy_s(params, xb, y_oh):
        return fns["energy_storkey"](
            params["layers"], params["hopfield"]["w"], params["strength"], xb, y_oh
        )

    t0 = time.perf_counter()
    s_test_m = eval_model(
        "storkey", s_pack, x_test, y_test, pred_s, args.batch_size, energy_s,
        replace_layer=args.storkey_replace_layer,
    )
    s_train_m = {
        "accuracy": s_hist["train_acc"][-1],
        "cross_entropy": s_hist["train_loss"][-1],
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        "energy_init": float("nan"),
        "energy_final": float("nan"),
        "energy_reduction": float("nan"),
        "reconstruction_mse": float("nan"),
        "inference_time_s": float("nan"),
        "peak_rss_mb": s_test_m["peak_rss_mb"],
        "hopfield_energy": s_hist["hopfield_energy"][-1],
        "w_norm": s_hist["w_norm"][-1],
        "w_eig_min": s_hist["w_eig_min"][-1],
        "w_eig_max": s_hist["w_eig_max"][-1],
        "w_eig_degenerate_frac": s_hist["w_eig_degenerate_frac"][-1],
        "zs3_var": s_hist["zs3_var"][-1],
    }
    s_eval_time = time.perf_counter() - t0
    s_hist["test_acc"] = [s_test_m["accuracy"]] * args.epochs

    s_etrace = np.asarray(energy_s(s_pack, x_test[: args.batch_size], y_batch))

    # Hopfield retrieval metrics
    retr = hopfield_retrieval_metrics(
        s_pack, x_test, n_samples=256 if args.quick else 512, key=jax.random.PRNGKey(seed + 99),
        replace_layer=args.storkey_replace_layer,
    )

    # Robustness
    rob_key = jax.random.PRNGKey(seed + 123)
    v_rob = robustness_eval("vanilla", v_pack, x_test, y_test, pred_v, rob_key, batch_size=args.batch_size)
    s_rob = robustness_eval(
        "storkey", s_pack, x_test, y_test, pred_s, rob_key, batch_size=args.batch_size,
        replace_layer=args.storkey_replace_layer,
    )

    # Reconstruction panel (noise σ=0.5)
    ck = jax.random.PRNGKey(seed + 7)
    n_show = 8
    orig = np.asarray(x_test[:n_show])
    corr = np.asarray(add_gaussian_noise(x_test[:n_show], 0.5, ck))
    _, _, zs_v, _ = pred_v(v_pack, jnp.asarray(corr))
    _, _, zs_s, _ = pred_s(s_pack, jnp.asarray(corr))
    recon_v = np.asarray(jax.nn.sigmoid(zs_v[1] @ v_layers[0]["w"].T))
    recon_s = np.asarray(jax.nn.sigmoid(zs_s[1] @ s_layers[0]["w"].T))

    return {
        "seed": seed,
        "vanilla": {
            "params": v_pack,
            "history": v_hist,
            "train_metrics": {k: v for k, v in v_train_m.items() if k not in ("y_true", "y_pred", "probs")},
            "test_metrics": {k: v for k, v in v_test_m.items() if k not in ("y_true", "y_pred", "probs")},
            "y_true": v_test_m["y_true"],
            "y_pred": v_test_m["y_pred"],
            "energy_trace": np.asarray(v_etrace),
            "robustness": v_rob,
            "timing": {
                "train_s_per_epoch": float(np.mean(v_hist["epoch_time"])),
                "total_train_s": v_train_time,
                "eval_s": v_eval_time,
                "peak_rss_mb": v_test_m["peak_rss_mb"],
            },
        },
        "storkey": {
            "params": s_pack,
            "history": s_hist,
            "train_metrics": {k: v for k, v in s_train_m.items() if k not in ("y_true", "y_pred", "probs")},
            "test_metrics": {k: v for k, v in s_test_m.items() if k not in ("y_true", "y_pred", "probs")},
            "y_true": s_test_m["y_true"],
            "y_pred": s_test_m["y_pred"],
            "energy_trace": np.asarray(s_etrace),
            "retrieval": {k: v for k, v in retr.items() if k != "hopfield_energy_trace"},
            "hopfield_energy_trace": np.asarray(retr["hopfield_energy_trace"]),
            "robustness": s_rob,
            "timing": {
                "train_s_per_epoch": float(np.mean(s_hist["epoch_time"])),
                "total_train_s": s_train_time,
                "eval_s": s_eval_time,
                "peak_rss_mb": s_test_m["peak_rss_mb"],
            },
        },
        "recon": {
            "original": orig,
            "corrupted": corr,
            "recon_vanilla": recon_v,
            "recon_storkey": recon_s,
        },
    }


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
    return out


def flatten_seed_metrics(seed_result: Dict[str, Any]) -> Dict[str, float]:
    row: Dict[str, float] = {"seed": float(seed_result["seed"])}
    for model in ("vanilla", "storkey"):
        tm = seed_result[model]["test_metrics"]
        tr = seed_result[model]["train_metrics"]
        timing = seed_result[model]["timing"]
        prefix = model
        row[f"{prefix}_train_acc"] = tr["accuracy"]
        row[f"{prefix}_test_acc"] = tm["accuracy"]
        row[f"{prefix}_test_ce"] = tm["cross_entropy"]
        row[f"{prefix}_precision"] = tm["precision"]
        row[f"{prefix}_recall"] = tm["recall"]
        row[f"{prefix}_f1"] = tm["f1"]
        row[f"{prefix}_energy_init"] = tm["energy_init"]
        row[f"{prefix}_energy_final"] = tm["energy_final"]
        row[f"{prefix}_energy_reduction"] = tm["energy_reduction"]
        row[f"{prefix}_infer_conv_steps"] = tm.get("inference_convergence_steps", float("nan"))
        row[f"{prefix}_recon_mse"] = tm["reconstruction_mse"]
        row[f"{prefix}_infer_time_s"] = tm["inference_time_s"]
        row[f"{prefix}_train_s_per_epoch"] = timing["train_s_per_epoch"]
        row[f"{prefix}_total_train_s"] = timing["total_train_s"]
        row[f"{prefix}_eval_s"] = timing["eval_s"]
        row[f"{prefix}_peak_rss_mb"] = timing["peak_rss_mb"]
        for std, vals in seed_result[model]["robustness"]["noise"].items():
            row[f"{prefix}_noise_{std}_acc"] = vals["accuracy"]
            row[f"{prefix}_noise_{std}_recon_mse"] = vals["reconstruction_mse"]
        for frac, vals in seed_result[model]["robustness"]["mask"].items():
            row[f"{prefix}_mask_{frac}_acc"] = vals["accuracy"]
            row[f"{prefix}_mask_{frac}_recon_mse"] = vals["reconstruction_mse"]
    retr = seed_result["storkey"]["retrieval"]
    row["storkey_retrieval_cosine"] = retr["retrieval_cosine"]
    row["storkey_retrieval_energy_final"] = retr["retrieval_energy_final"]
    row["storkey_retrieval_convergence_steps"] = retr["retrieval_convergence_steps"]
    if "hopfield_energy" in seed_result["storkey"]["test_metrics"]:
        row["storkey_hopfield_energy"] = seed_result["storkey"]["test_metrics"]["hopfield_energy"]
    tr = seed_result["storkey"]["train_metrics"]
    for key in ("w_norm", "w_eig_min", "w_eig_max", "w_eig_degenerate_frac", "zs3_var"):
        if key in tr:
            row[f"storkey_{key}"] = tr[key]
    return row


def write_csv(path: Path, rows: List[Dict[str, float]], agg: Dict[str, Dict[str, float]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        # Aggregate rows
        mean_row = {k: agg[k]["mean"] if k in agg else "" for k in fieldnames}
        mean_row["seed"] = "mean"
        std_row = {k: agg[k]["std"] if k in agg else "" for k in fieldnames}
        std_row["seed"] = "std"
        w.writerow(mean_row)
        w.writerow(std_row)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("Architecture A:", architecture_description("vanilla"))
    print("Architecture B:", architecture_description("storkey"))

    data = load_mnist()
    if args.quick:
        x_train, y_train, x_test, y_test = _subset(data, 1000, 500)
        args.epochs = min(args.epochs, 2)
        print(f"QUICK mode: train={len(x_train)} test={len(x_test)} epochs={args.epochs}")
    else:
        x_train, y_train, x_test, y_test = data.x_train, data.y_train, data.x_test, data.y_test

    print(
        f"Config: epochs={args.epochs} batch={args.batch_size} "
        f"infer_steps={args.infer_steps} eta_infer={args.eta_infer} "
        f"hopfield_s={args.hopfield_strength} storkey_lr={args.storkey_lr} "
        f"w_weight_decay={args.w_weight_decay} replace_layer={args.storkey_replace_layer} "
        f"seeds={args.seeds}"
    )

    fns = build_jitted(
        infer_steps=args.infer_steps,
        eta_infer=args.eta_infer,
        storkey_lr=args.storkey_lr,
        lr=args.lr,
        weight_decay=args.weight_decay,
        w_weight_decay=args.w_weight_decay,
        replace_layer=args.storkey_replace_layer,
    )

    seed_results = []
    metric_rows = []
    for seed in args.seeds:
        result = run_seed(args, seed, x_train, y_train, x_test, y_test, fns)
        seed_results.append(result)
        row = flatten_seed_metrics(result)
        metric_rows.append(row)
        # Persist per-seed JSON (arrays dropped)
        serializable = {
            "seed": seed,
            "vanilla": {
                "train_metrics": result["vanilla"]["train_metrics"],
                "test_metrics": result["vanilla"]["test_metrics"],
                "timing": result["vanilla"]["timing"],
                "history": {
                    k: [float(x) for x in v]
                    for k, v in result["vanilla"]["history"].items()
                },
                "robustness": result["vanilla"]["robustness"],
            },
            "storkey": {
                "train_metrics": result["storkey"]["train_metrics"],
                "test_metrics": result["storkey"]["test_metrics"],
                "timing": result["storkey"]["timing"],
                "history": {
                    k: [float(x) for x in v]
                    for k, v in result["storkey"]["history"].items()
                },
                "retrieval": result["storkey"]["retrieval"],
                "robustness": result["storkey"]["robustness"],
            },
        }
        with (raw_dir / f"seed_{seed}.json").open("w") as f:
            json.dump(serializable, f, indent=2)

    # Aggregate over seeds (exclude 'seed' column for stats)
    agg_keys = [k for k in metric_rows[0] if k != "seed"]
    agg = aggregate([{k: r[k] for k in agg_keys} for r in metric_rows])
    write_csv(out_dir / "metrics.csv", metric_rows, agg)

    with (out_dir / "hyperparameters.json").open("w") as f:
        json.dump(
            {
                "dataset": "MNIST",
                "dims": "784→256→128→10 (+ StorkeyHopfield(128) for model B)",
                "activation_hidden": "sigmoid (Linear); tanh (Hopfield)",
                "optimizer": "AdamW",
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "infer_steps": args.infer_steps,
                "eta_infer": args.eta_infer,
                "hopfield_strength": args.hopfield_strength,
                "storkey_lr": args.storkey_lr,
                "seeds": args.seeds,
                "quick": args.quick,
                "note_storkey": (
                    "Hopfield uses fixed strength s and classical Storkey updates "
                    "(lr=storkey_lr) instead of AdamW on W; Linear layers share AdamW "
                    "settings with Vanilla PC. After each Storkey update, W is "
                    "symmetrized and spectrally clipped: eigenvalues in the degenerate "
                    "(0, 1) interval — where E_hop = (1/2D) z^T (W^2 - W) z has negative "
                    "curvature since per-mode factor is λ(λ - 1) < 0 — are set to 1.0 "
                    "(stability boundary) instead of 0.0. "
                    "Optional AdamW-style weight decay on W via --w-weight-decay."
                ),
            },
            f,
            indent=2,
        )

    # Plots from last seed + mean histories averaged
    last = seed_results[-1]
    mean_hist = {
        "vanilla": {
            "train_acc": np.mean([r["vanilla"]["history"]["train_acc"] for r in seed_results], axis=0),
            "test_acc": np.mean(
                [[r["vanilla"]["test_metrics"]["accuracy"]] * args.epochs for r in seed_results],
                axis=0,
            ),
            "train_loss": np.mean([r["vanilla"]["history"]["train_loss"] for r in seed_results], axis=0),
        },
        "storkey": {
            "train_acc": np.mean([r["storkey"]["history"]["train_acc"] for r in seed_results], axis=0),
            "test_acc": np.mean(
                [[r["storkey"]["test_metrics"]["accuracy"]] * args.epochs for r in seed_results],
                axis=0,
            ),
            "train_loss": np.mean([r["storkey"]["history"]["train_loss"] for r in seed_results], axis=0),
        },
    }
    # Better test-acc curve: evaluate only final; show as horizontal reference via last epoch fill
    # Use per-epoch train curves; test shown as final value repeated (documented)

    plot_architecture_diagrams(plots_dir)
    plot_accuracy_curves(mean_hist, plots_dir)
    plot_loss_curves(mean_hist, plots_dir)
    plot_energy_reduction(
        {
            "vanilla": np.mean([r["vanilla"]["energy_trace"] for r in seed_results], axis=0),
            "storkey": np.mean([r["storkey"]["energy_trace"] for r in seed_results], axis=0),
        },
        plots_dir,
    )
    plot_hopfield_energy(
        np.mean([r["storkey"]["hopfield_energy_trace"] for r in seed_results], axis=0),
        plots_dir,
    )

    # Average robustness across seeds
    def mean_rob(model):
        noise_levels = sorted(seed_results[0][model]["robustness"]["noise"].keys())
        mask_levels = sorted(seed_results[0][model]["robustness"]["mask"].keys())
        out = {"noise": {}, "mask": {}}
        for lv in noise_levels:
            out["noise"][lv] = {
                "accuracy": float(
                    np.mean([r[model]["robustness"]["noise"][lv]["accuracy"] for r in seed_results])
                ),
                "reconstruction_mse": float(
                    np.mean(
                        [r[model]["robustness"]["noise"][lv]["reconstruction_mse"] for r in seed_results]
                    )
                ),
            }
        for lv in mask_levels:
            out["mask"][lv] = {
                "accuracy": float(
                    np.mean([r[model]["robustness"]["mask"][lv]["accuracy"] for r in seed_results])
                ),
                "reconstruction_mse": float(
                    np.mean(
                        [r[model]["robustness"]["mask"][lv]["reconstruction_mse"] for r in seed_results]
                    )
                ),
            }
        return out

    rob = {"vanilla": mean_rob("vanilla"), "storkey": mean_rob("storkey")}
    plot_noise_robustness(rob, plots_dir)
    plot_mask_robustness(rob, plots_dir)
    plot_reconstructions(
        last["recon"]["original"],
        last["recon"]["corrupted"],
        last["recon"]["recon_vanilla"],
        last["recon"]["recon_storkey"],
        plots_dir,
    )
    plot_confusion_matrices(
        last["vanilla"]["y_true"],
        last["vanilla"]["y_pred"],
        last["storkey"]["y_true"],
        last["storkey"]["y_pred"],
        plots_dir,
    )
    timing = {
        "vanilla": {
            "train_s_per_epoch": agg["vanilla_train_s_per_epoch"]["mean"],
            "total_train_s": agg["vanilla_total_train_s"]["mean"],
            "eval_s": agg["vanilla_eval_s"]["mean"],
        },
        "storkey": {
            "train_s_per_epoch": agg["storkey_train_s_per_epoch"]["mean"],
            "total_train_s": agg["storkey_total_train_s"]["mean"],
            "eval_s": agg["storkey_eval_s"]["mean"],
        },
    }
    plot_timing(timing, plots_dir)

    # Console summary
    print("\n" + "=" * 72)
    print("RESULTS (mean ± std over seeds)")
    print("=" * 72)
    for model in ("vanilla", "storkey"):
        print(f"\n{model.upper()}")
        for metric in ("test_acc", "train_acc", "test_ce", "f1", "energy_reduction", "recon_mse"):
            key = f"{model}_{metric}"
            print(f"  {metric:20s} {agg[key]['mean']:.4f} ± {agg[key]['std']:.4f}")
    print(
        f"\nStorkey retrieval cosine: "
        f"{agg['storkey_retrieval_cosine']['mean']:.4f} ± {agg['storkey_retrieval_cosine']['std']:.4f}"
    )
    print(f"\nWrote {out_dir / 'metrics.csv'}")
    print(f"Plots in {plots_dir}")


if __name__ == "__main__":
    main()
