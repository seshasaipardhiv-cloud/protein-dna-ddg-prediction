# STAGE 84 — FORENSIC AUDIT OF STAGE 83 BENCHMARK COLLAPSE

## Executive Summary
Stage 83 experienced a severe degradation on the frozen benchmark:
* Stage 76 Champion: $\text{SSE} = 1010.6647, R^2 = 0.300099, \text{MAE} = 0.7051$
* Stage 83 Meta-Model: $\text{SSE} = 1477.1097, R^2 = -0.022921, \text{MAE} = 0.8444$
* $\Delta\text{SSE} = \mathbf{+466.4450}$

This forensic audit inspected row ordering, coordinate conventions, thermodynamic signs, and gating formulas across historical models to establish the precise mathematical root cause.

---

## Historical Benchmark Model Distributions ($N=976$)

| Model Name | Mean | Std Dev | Min | Max | Correlation with $y_{true}$ | Correlation with Stage 76 | Benchmark SSE | Capital $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth ($y_{true}$)** | **-0.2222** | **1.2164** | **-6.19** | **3.03** | **1.0000** | **+0.5499** | **0.00** | **1.000000** |
| **Stage 76 (Champion)** | -0.1650 | 0.6574 | -2.48 | 1.71 | +0.5499 | +1.0000 | 1010.66 | 0.300099 |
| **Stage 78** | -0.1273 | 0.6629 | -2.38 | 1.71 | +0.5521 | +0.9967 | 1012.80 | 0.298617 |
| **Stage 81 (Robust Core)** | -0.0254 | 0.0477 | -0.15 | 0.72 | +0.0979 | +0.1031 | 1472.95 | -0.020043 |
| **Stage 83 (Pure Physics)** | 0.1153 | 0.2361 | -0.49 | 1.19 | +0.1007 | +0.2337 | 1553.16 | -0.075584 |
| **Stage 83 (Meta Fusion)** | 0.0953 | 0.2340 | -0.53 | 0.98 | +0.2137 | +0.4431 | 1477.11 | -0.022921 |


---

## Forensic Findings

### 1. Verification of Canonical Ordering and Signs
* **Mutation Alignment:** Row ordering, canonical keys (`BENCH_1A02_K_0_A`, etc.), complex IDs (93 complexes), and residue mutations are 100% identical between `STAGE76_PREDICTIONS.csv`, `benchmark_features.parquet`, and `benchmark_labels.parquet`.
* **Thermodynamic Sign Convention:** The project's convention $\Delta\Delta G = \Delta G_{WT} - \Delta G_{MUT}$ is consistent across all files.

### 2. The Gating Fallacy That Caused the Collapse
In Stage 83, the meta-model was defined as:
$$\hat y_{83} = \alpha(X) \hat y_{76} + (1 - \alpha(X)) \hat y_{physics}$$
* Because the physical response model $\hat y_{physics}$ achieved very low training SSE on the development pool, the learned weighting parameter collapsed to **$\alpha \approx 0.07$** (mean $\alpha = 0.0747$).
* On the benchmark, this meant **92.5% of the prediction was determined by $\hat y_{physics}$** and only **7.5% was determined by Stage 76**.
* But on the benchmark:
  * Stage 76 correlation with ground truth is **+0.5499**.
  * $\hat y_{physics}$ correlation with ground truth is only **+0.1007**.
  * Stage 76 mean is **-0.1650** (true mean: **-0.2222**).
  * $\hat y_{physics}$ mean is **+0.1153** (a $+0.337$ kcal/mol systematic positive bias).
* When a high-accuracy, calibrated predictor ($r=0.55$) is 92.5% replaced by a low-correlation, positively biased predictor ($r=0.10$), the squared error must mathematically explode:
  $$\text{SSE}: 1010.66 \rightarrow 1477.11 \quad (\Delta = +466.45)$$

---

## Actionable Requirements for Stage 84

1. **Stage 76 is the Immutable Prior:** Under no circumstances should Stage 76 ever be convex-blended away or replaced. Stage 76 provides $100\%$ of the baseline prediction.
2. **Learn Only the Nullspace:** The new physical model must predict **only the residual** $e_{76} = y - \hat y_{76}$.
3. **Strict Zero-Mean Regularization:** The correction $c(X) \approx w(X) \mu_e(X)$ must naturally shrink toward **zero** whenever evidence or domain similarity is weak.
4. **Target-Domain Physical Adaptation:** Use unlabeled benchmark structures to adapt the feature distributions before computing residual updates.
