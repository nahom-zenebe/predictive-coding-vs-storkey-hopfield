# Vanilla PC vs Storkey-Hopfield PC (JAX)

Comparing hierarchical predictive coding with and without a Storkey associative-memory layer on Fashion-MNIST.

**Math references** (no FabricPC dependency):
- [FabricPC Storkey Hopfield demo](https://github.com/trueagi-io/FabricPC/blob/main/examples/storkey_hopfield_demo.py)
- [FabricPC predictive coding quickstart](https://github.com/trueagi-io/FabricPC/blob/main/docs/user_guides/02_quickstart.md)

---

## Motivation

Predictive coding (PC) minimizes prediction error layer-by-layer. Hopfield networks store attractors that can denoise corrupted patterns. This project asks:

1. Does a Storkey Hopfield layer change classification, energy dynamics, and reconstruction?
2. Does attractor dynamics improve robustness under noise and masking?
3. How do the models differ in compute cost?

---

## Predictive Coding

PC is a bilevel optimization:

- **Inference** (weights fixed): `z ← z - η · ∂E/∂z`
- **Learning** (states fixed at z*): `θ ← AdamW(θ, ∂E/∂θ)`

For a Linear node with prediction `μ = σ(z_prev · W + b)`, the energy is:

```
E_pc = 0.5 · ||z - μ||²
```

Training clamps both input `x` and target `y`; evaluation clamps only `x`.

---

## Storkey Hopfield

**Weight update** — for pattern `ξ` and local field `h = W·ξ`:

```
ΔW = (1/D) · (ξξᵀ - ξhᵀ - hξᵀ),  then  W ← 0.5·(W + Wᵀ)
```

Implemented in `src/storkey.py`. This is a local rule, not gradient descent.

**Attractor energy** (used during PC inference):

```
E_hop = (1/2D) · zᵀ·(W² - W)·z
Total: E = E_pc + s · E_hop
```

**Forward prediction** (probe blend, s = strength):

```
μ = tanh( probe/(1+s)  +  (probe·W)·s/(1+s) )
```

At `s=0` this reduces to `tanh(probe)`. Larger `s` emphasizes the associative projection.

**Storkey-specific settings:**

| Setting | Value | Reason |
|---|---|---|
| Hopfield strength `s` | 2.0 | FabricPC demo default |
| Activation | tanh | Bipolar attractor geometry |
| W learning | Storkey rule, lr=0.05 | Local rule, not AdamW |
| Linear layers | AdamW lr=1e-3, wd=0.1 | Same as Vanilla PC |
| W weight decay | 1e-2 | Controls weight scale |
| Spectral clipping | eigenvalues in (0,1) → 1.0 | Keeps latent manifold stable |

---

## Architectures

**Model A — Vanilla PC**
```
pixels(784) → Linear(256, σ) → Linear(128, σ) → Linear(10, softmax+CE)
```

**Model B — Storkey-Hopfield PC**
```
pixels(784) → Linear(128, σ) → StorkeyHopfield(128, tanh, s=2) → Linear(10, softmax+CE)
```

The Hopfield weight `W` is square `(128×128)` — width-preserving, so it sits between two fixed-width layers. The 784→128 projection is handled by the preceding Linear layer.

**Information flow:**
1. Clamp `x` (and `y` during training)
2. Seed latents with one forward pass
3. Iterate inference: predictions → errors → `∂E/∂z` → latent update
4. Update Linear weights with AdamW at `z*`
5. (Model B only) Apply Storkey `ΔW` on the Hopfield latent

---

## Project Layout

```
strokefield-vs-predictive-coding/
├── src/
│   ├── models.py              # init, architecture
│   ├── predictive_coding.py   # inference + learning
│   ├── storkey.py             # Storkey rule, Hopfield energy
│   ├── data.py                # Fashion-MNIST + corruptions
│   └── evaluation.py          # metrics + plots
├── experiments/
│   └── compare.py             # multi-seed study
├── results/
│   ├── metrics.csv
│   ├── hyperparameters.json
│   ├── raw/
│   └── plots/
├── tests/
│   └── test_algorithms.py
└── requirements.txt
```

---

## Setup & Tests

```bash
cd strokefield-vs-predictive-coding
python3 -m pip install -r requirements.txt
python3 -m pytest tests/test_algorithms.py -q
```

---

## Running Experiments

```bash
# Full study: 3 seeds × 30 epochs
python3 -m experiments.compare

# Sweep Hopfield strengths
python3 -m experiments.compare --sweep-strengths 0.5,1.0,2.0,4.0 --w-weight-decay 1e-2

# Quick smoke run (1k train / 500 test, 2 epochs)
python3 -m experiments.compare --quick
```

**Training config:**

| Parameter | Value |
|---|---|
| Dataset | Fashion-MNIST (flat, [0,1]) |
| Dims | 784 → 256 → 128 → 10 |
| Activation | Sigmoid |
| Optimizer | AdamW lr=0.001, wd=0.1 |
| Batch size | 200 |
| Epochs | 30 |
| Inference steps | 20, η=0.05 |
| Seeds | 0, 1, 2 |

---

## Results

### Classification (mean ± std, 3 seeds × 30 epochs)

| Model | Test acc | Train acc | Test CE | F1 |
|---|---|---|---|---|
| Vanilla PC | 0.8762 ± 0.0040 | 0.9039 ± 0.0003 | 0.3403 ± 0.0047 | 0.8768 ± 0.0034 |
| Storkey PC | 0.8770 ± 0.0009 | 0.9167 ± 0.0006 | 0.3461 ± 0.0008 | 0.8765 ± 0.0007 |

### Hopfield diagnostics

| Metric | Mean ± std |
|---|---|
| Retrieval cosine | 0.9420 ± 0.0004 |
| Energy reduction | 0.0437 ± 0.0012 |
| Recon MSE | 0.1390 ± 0.0020 |

### Robustness tested on
- Clean images
- Gaussian noise σ ∈ {0.1, 0.3, 0.5, 1.0}
- Random pixel masks {10%, 30%, 50%}

### Output plots (`results/plots/`)

| # | File | Content |
|---|---|---|
| 1 | `01_architecture_diagrams.png` | Both architectures |
| 2 | `02_accuracy_comparison.png` | Train/test accuracy |
| 3 | `03_loss_curves.png` | Training loss |
| 4 | `04_energy_reduction.png` | Inference energy |
| 5 | `05_hopfield_energy.png` | Hopfield retrieval energy |
| 6 | `06_noise_robustness.png` | Noise sweep |
| 7 | `07_mask_robustness.png` | Mask sweep |
| 8 | `08_reconstructions.png` | Original / corrupted / reconstructed |
| 9 | `09_confusion_matrices.png` | Confusion matrices |
| 10 | `10_timing.png` | Train/eval timing |

---

## Interpretation

- **Clean accuracy** — Storkey PC (0.8770) and Vanilla PC (0.8762) are now essentially tied on test accuracy. Storkey trains higher (0.9167 vs 0.9039), suggesting the Hopfield layer adds representational capacity without hurting generalisation at this scale.
- **Energy reduction** — Storkey reduces inference energy ~4.6× more than Vanilla (0.0437 vs 0.0094), showing the Hopfield term actively reshapes the inference landscape.
- **Retrieval** — cosine similarity of 0.9420 confirms the Hopfield memory is storing and retrieving latent patterns reliably.
- **Noise/mask** — if Storkey degrades more slowly as noise or mask fraction grows, that supports attractor denoising of the 128-d latent.
- **Compute** — Storkey adds ~6s/epoch overhead (eigendecomposition + Storkey update on 128×128 W).

---

## Limitations

- Hopfield sits at 128-d only; width-homogeneous stacks (all-64) are a different comparison.
- Pixel reconstruction uses `z1 · W0ᵀ` (linear transpose decode), not a dedicated decoder.
- Fixed 20 inference steps, not adaptive convergence.
- Full 3×30-epoch CPU runs are slow; use `--quick` for development.
