# Vanilla Predictive Coding vs Storkey-Hopfield Predictive Coding (JAX)

A minimal, reproducible JAX/Optax study comparing hierarchical predictive coding with and without a Storkey associative-memory layer on MNIST.

**References used for mathematics only** (no FabricPC dependency):

- [FabricPC Storkey Hopfield demo](https://github.com/trueagi-io/FabricPC/blob/main/examples/storkey_hopfield_demo.py)
- [FabricPC predictive coding quickstart](https://github.com/trueagi-io/FabricPC/blob/main/docs/user_guides/02_quickstart.md)

---

## 1. Motivation and objective

Predictive coding (PC) explains perception as iterative energy minimization: each layer predicts the layer below, and prediction errors drive latent-state updates, then local weight updates. Associative memories such as Hopfield networks store attractors that can denoise incomplete or corrupted patterns.

This project asks:

1. Does inserting a **Storkey Hopfield** memory into a PC hierarchy change classification, energy dynamics, and reconstruction on MNIST?
2. Under **noise and masking**, does attractor dynamics improve robustness relative to vanilla PC?
3. How do the models differ in inference/train cost?

Both models share data, seeds, optimizer settings for Linear layers, and inference schedules so differences are attributable to the Hopfield component and its learning rule.

---

## 2. Predictive coding foundations

PC is a **bilevel** optimization.

**Inner loop — inference** (weights fixed):

\[
z \leftarrow z - \eta_{\mathrm{infer}}\,\frac{\partial E}{\partial z}
\]

**Outer loop — learning** (states fixed at \(z^\star\)):

\[
\theta \leftarrow \mathrm{Optax}\!\left(\theta,\;\frac{\partial E}{\partial \theta}\Big|_{z^\star}\right)
\]

For a Linear node with prediction \(\mu = \sigma(z_{\mathrm{prev}}W + b)\), Gaussian energy is

\[
E_{\mathrm{pc}} = \tfrac{1}{2}\,\lVert z - \mu \rVert^2.
\]

The classifier uses cross-entropy between the clamped one-hot target \(y\) and \(\mathrm{softmax}(\mathrm{logits})\).

During training, the input is clamped to \(x\) and the output to \(y\). During evaluation, only \(x\) is clamped; the output state is free.

---

## 3. Storkey Hopfield foundations

### 3.1 Classical Storkey weight update

For pattern \(\xi \in \mathbb{R}^{D}\) and local field \(h = W\xi\):

\[
\Delta W = \frac{1}{D}\bigl(\xi\xi^{\mathsf T} - \xi h^{\mathsf T} - h\xi^{\mathsf T}\bigr),
\]

then \(W \leftarrow \tfrac{1}{2}(W + W^{\mathsf T})\).

This is implemented directly in `src/storkey.py` (`storkey_update`). It is **not** gradient descent on \(E_{\mathrm{hop}}\).

### 3.2 Attractor energy (used in PC inference)

\[
E_{\mathrm{hop}} = \frac{1}{2D}\,z^{\mathsf T}(W^{2} - W)\,z
\]

Total energy at the Hopfield node:

\[
E = E_{\mathrm{pc}} + s\,E_{\mathrm{hop}}.
\]

### 3.3 Forward prediction (probe blend)

\[
\mu = \tanh\!\left(\frac{\mathrm{probe}}{1+s} + (\mathrm{probe}\,W)\,\frac{s}{1+s}\right)
\]

At \(s=0\), \(\mu=\tanh(\mathrm{probe})\) (pass-through). Larger \(s\) emphasizes the associative projection.

**Storkey-specific settings (documented, not forced equal to AdamW on \(W\)):**

| Setting | Value | Reason |
|---|---|---|
| Hopfield strength \(s\) | 2.0 (fixed) | Matches FabricPC demo default for attractor scale |
| Hopfield activation | \(\tanh\) | Bipolar-friendly attractor geometry |
| \(W\) learning | Storkey rule, lr \(=0.05\) | Mathematical Storkey update, not AdamW |
| Linear layers | AdamW \(10^{-3}\), wd \(0.1\) | Same as Vanilla PC |

---

## 4. Architectures

### Model A — Vanilla PC

```
pixels(784) → Linear(256, σ) → Linear(128, σ) → Linear(10, softmax+CE)
```

### Model B — Storkey-Hopfield PC

```
pixels(784) → Linear(256, σ) → Linear(128, σ)
            → StorkeyHopfield(128, tanh, s=2)
            → Linear(10, softmax+CE)
```

### Design decision: Hopfield does **not** replace a Linear layer

Storkey memory uses a **square** \(W \in \mathbb{R}^{D\times D}\) (width-preserving). It cannot implement \(784\to256\) or \(256\to128\). Those projections remain Linear. The Hopfield node is inserted **after** the 128-d representation as an associative memory on that latent manifold: PC inference still settles all free latents; Storkey updates store the converged Hopfield state.

Architecture diagrams are written to `results/plots/01_architecture_diagrams.png` when you run the experiment.

**Information flow (both models):**

1. Clamp \(x\) (and \(y\) when training).
2. Seed latents with one forward pass.
3. Iterate inference: predictions → errors → \(\partial E/\partial z\) → latent update.
4. At \(z^\star\), update Linear weights with AdamW on \(E\).
5. (Model B only) Apply Storkey \(\Delta W\) on the Hopfield latent.

---

## 5. Project layout

```
pc-storkey-jax/          (this repository)
├── src/
│   ├── models.py              # init, architecture docs
│   ├── predictive_coding.py   # inference + learning
│   ├── storkey.py             # Storkey rule, Hopfield energy
│   ├── data.py                # MNIST + corruptions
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
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 6. Setup

```bash
cd strokefield-vs-predictive-coding
python3 -m pip install -r requirements.txt
```

CPU is sufficient (`jax` CPU backend). CUDA is optional.

---

## 7. Tests

```bash
python3 -m pytest tests/test_algorithms.py -q
```

Covers Storkey vs Hebbian, energy-gradient consistency, inference energy reduction, JIT train/predict smoke tests, and seed reproducibility.

---

## 8. Experiments

```bash
# Full study: 3 seeds × 20 epochs × full MNIST
python3 -m experiments.compare

# Smoke run (1k train / 500 test, 2 epochs)
python3 -m experiments.compare --quick
```

Outputs:

- `results/metrics.csv` — per-seed metrics + mean/std rows
- `results/hyperparameters.json` — exact settings
- `results/raw/seed_*.json` — detailed per-seed logs
- `results/plots/01_…10_*.png` — research figures

### Training configuration

| Parameter | Value |
|---|---|
| Dataset | MNIST (flat, \([0,1]\)) |
| Dims | \(784 \to 256 \to 128 \to 10\) |
| Hidden activation | Sigmoid (Linear) |
| Init | Xavier uniform |
| Optimizer (Linear) | AdamW |
| Learning rate | \(0.001\) |
| Weight decay | \(0.1\) |
| Batch size | \(200\) |
| Epochs | \(20\) |
| Inference steps | \(20\) |
| \(\eta_{\mathrm{infer}}\) | \(0.05\) |
| Seeds | \(0,1,2\) |

---

## 9. Evaluation metrics

| Family | Metrics | Applies to |
|---|---|---|
| Classification | train/test accuracy, CE, precision, recall, F1 | Both |
| Predictive coding | energy init/final/reduction, recon MSE, inference time | Both |
| Hopfield memory | Hopfield energy, retrieval cosine, retrieval convergence steps | Storkey only |
| Compute | train s/epoch, total train, eval time, peak RSS | Both |

### Robustness

- Clean images
- Gaussian noise \(\sigma \in \{0.1, 0.3, 0.5, 1.0\}\)
- Random pixel masks \(\{10\%, 30\%, 50\%\}\)

---

## 10. Results

> **Populate this section after running `python3 -m experiments.compare`.**  
> Tables below are filled from `results/metrics.csv`.

### Classification (mean ± std)

| Model | Test acc | Train acc | Test CE | F1 |
|---|---|---|---|---|
| Vanilla PC | *run experiment* | | | |
| Storkey PC | *run experiment* | | | |

### PC energy and reconstruction

| Model | \(E_{\mathrm{init}}\) | \(E_{\mathrm{final}}\) | \(\Delta E\) | Recon MSE |
|---|---|---|---|---|
| Vanilla PC | *run experiment* | | | |
| Storkey PC | *run experiment* | | | |

### Hopfield-only

| Metric | Mean ± std |
|---|---|
| Hopfield energy | *run experiment* |
| Retrieval cosine | *run experiment* |
| Retrieval convergence steps | *run experiment* |

### Plots

| # | File | Content |
|---|---|---|
| 1 | `results/plots/01_architecture_diagrams.png` | Both architectures |
| 2 | `results/plots/02_accuracy_comparison.png` | Train/test accuracy |
| 3 | `results/plots/03_loss_curves.png` | Training loss |
| 4 | `results/plots/04_energy_reduction.png` | Inference energy |
| 5 | `results/plots/05_hopfield_energy.png` | Hopfield retrieval energy |
| 6 | `results/plots/06_noise_robustness.png` | Noise sweep |
| 7 | `results/plots/07_mask_robustness.png` | Mask sweep |
| 8 | `results/plots/08_reconstructions.png` | Original / corrupted / recon |
| 9 | `results/plots/09_confusion_matrices.png` | Confusion matrices |
| 10 | `results/plots/10_timing.png` | Train/eval timing |

---

## 11. Performance analysis (how to interpret)

After real runs, interpret differences along these axes:

1. **Clean accuracy** — On clean MNIST, FabricPC-style Hopfield substitutions often show little gain; attractors matter most when inputs are corrupted.
2. **Noise / mask** — If Storkey test accuracy degrades more slowly as \(\sigma\) or mask fraction grows, that supports attractor denoising of the 128-d latent.
3. **Energy** — Extra \(s E_{\mathrm{hop}}\) changes the inference landscape; compare \(\Delta E\) and final energy, not accuracy alone.
4. **Cost** — Model B adds a \(128\times128\) memory, Hopfield energy grads, and Storkey updates; expect higher time per epoch.
5. **Why they differ** — Vanilla PC fits hierarchical predictions only. Storkey PC also pulls latents toward stored attractors and updates \(W\) with a capacity-oriented local rule, which can stabilize representations under corruption while adding bias on clean data.

---

## 12. Limitations

- Hopfield sits at 128-d only; width-homogeneous stacks (all-64) as in FabricPC demos are a different comparison.
- Pixel reconstruction uses \(z_1 W_0^{\mathsf T}\) (linear transpose decode), not a dedicated generative decoder.
- Fixed inference step count (20), not adaptive convergence.
- CPU runs of full \(3\times20\) epochs are slow; use `--quick` for development.
- Classical Storkey updates on every batch can accumulate scale in \(W\); monitor Hopfield energy.

---

## 13. Conclusions

Fill after the multi-seed run. Expected qualitative pattern (hypothesis, not fabricated result): similar clean accuracy; Storkey advantage mainly under strong noise/masking; higher compute for Storkey.

---

## 14. Citation-style references

- Storkey, A. (1997). Increasing the capacity of a Hopfield network without sacrificing functionality. *ICANN*.
- Rao & Ballard (1999). Predictive coding in the visual cortex. *Nature Neuroscience*.
- FabricPC documentation and StorkeyHopfield node design (math reference only).
