# STAGE 17 — FINAL SCIENTIFIC REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 17 — Mechanistic Edge Remodeling, Local Perturbation Modeling, Strict D3 Validation, and ΔΔG Incremental-Value Test  
**Date:** October 2026  
**Parent Verified Baseline:** Stage 16 commit `33a1b81ef`  

---

## 1. Executive Summary & Scientific Decision Tree

Stage 17 investigated two foundational scientific questions:
1. *Can mutation-induced protein–DNA structural perturbation be modeled as a mechanistic combination of local geometric deformation and interface-edge remodeling, with robust sequence/family-unseen generalization?*
2. *Does corrected structural information provide statistically defensible incremental value for downstream $\Delta\Delta G$ prediction?*

### Formal Decision Tree Selections:
* **Structural Domain — Primary:** **CASE B**: *Local geometric perturbation is learnable; contact remodeling remains an unresolved harder task.*
  - On the strictly sequence-unseen Benchmark D3 ($N=17$, sequence identity $\le 20.14\%$, 15 unseen wild-type complexes), the preregistered 8.0 Å internal deformation scalar generalized with **Pearson $r = +0.6910$** and **Spearman $\rho = +0.5793$**.
  - In contrast, contact-count prediction on D3 remains noisy (B4 direct count MAE = 11.89, $r = +0.0401$; zero-change baseline B0 MAE = 6.18, $p = 0.001$).
* **Hydrogen Bond Domain:** **CASE D**: *Target orientation is mathematically consistent (`MUT - WT`), but $\Delta\text{HBonds}$ is officially declared UNRESOLVED due to crystallographic resolution and hydration heterogeneity.*
* **Downstream Free Energy Domain:** **CASE E**: *Downstream structural features demonstrate ranking/residual correlation ($r = -0.230$, $p = 0.021$ with chemistry residuals) without demonstrated absolute predictive improvement ($\Delta\text{MAE} = +0.16$ kcal/mol, $p = 0.148$; $R^2 < 0$).*

---

## 2. Benchmark Governance & Immutability Audit

All historical benchmarks remain cryptographically frozen and uncorrupted:
* **Stage 10 Frozen Benchmark:** SHA-256 `51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f` (VERIFIED / INTACT).
* **Stage 16 Benchmark D2:** SHA-256 `758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8` (VERIFIED / FROZEN REFERENCE).
* **Stage 17 Benchmark D3:** SHA-256 `8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28` (VERIFIED / FROZEN BEFORE EVALUATION).
* **Historical Stage 76 $\Delta\Delta G$ Champion:** $N=976$, 93 unseen complexes, $R^2 = 0.300099$, $\text{RMSE} = 1.0176$ kcal/mol, $\text{MAE} = 0.7051$ kcal/mol, Pearson $r = 0.5499$ (VERIFIED / PRESERVED).

---

## 3. Strict One-Shot Benchmark D3 Scorecard

Benchmark D3 represents a strict generalization test:
* $N = 17$ validated experimental WT→MUT pairs
* 15 distinct wild-type protein–DNA complexes
* Maximum sequence identity to training pool: **20.14%** (strict $<25.0\%$ threshold satisfied)
* Zero complex overlap, zero mutation overlap, zero structure overlap with Development, D2, or Stage 10.

| Domain | Target | Model | MAE | RMSE | Pearson $r$ | Spearman $\rho$ | Status / Findings |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Local Geometry** | Internal Deformation (8.0 Å) | B4 GBDT | **1.761 Å** | **2.319 Å** | **+0.6910** | **+0.5793** | **Strong Generalization** |
| **C$\alpha$ Motion** | C$\alpha$ Displacement (Kabsch) | B4 GBDT | 0.732 Å | 0.906 Å | -0.3009 | -0.3172 | Global rigid drift dominates |
| **Contacts** | Residue-Pair $\Delta\text{Contacts}$ | B0 Zero-Change | 6.176 | 8.788 | 0.0000 | 0.0000 | Conservative baseline |
| **Contacts** | Residue-Pair $\Delta\text{Contacts}$ | B4 Direct GBDT | 11.886 | 16.466 | +0.0401 | -0.0934 | High variance on unseen folds |
| **Contacts** | Residue-Pair $\Delta\text{Contacts}$ | B5 Local Specialist | 16.682 | 21.242 | -0.4823 | -0.5012 | Negative transfer on D3 |
| **Contacts** | Residue-Pair $\Delta\text{Contacts}$ | E2 Reconstructed | 18.907 | 22.323 | +0.3571 | +0.4106 | Moderate ranking; elevated MAE |
| **Contacts** | Residue-Pair $\Delta\text{Contacts}$ | E3 Calibrated Recon | 15.355 | 18.010 | +0.4045 | +0.4524 | Best reconstructed ranking |
| **Edges** | Contact Loss ($e \in \text{WT}$) | E2 Edge GBDT | N/A | Brier: 0.264 | AUROC: **0.6288** | AUPRC: **0.6859** | Edge-level classification signal |
| **Edges** | Contact Gain ($e \notin \text{WT}$) | E2 Edge GBDT | N/A | Brier: 0.139 | AUROC: **0.5808** | AUPRC: **0.0989** | Rare gain event detection |
| **Polar Contacts** | $\Delta\text{HBonds}$ (Diagnostic) | B4 GBDT | 4.682 | 6.129 | +0.1072 | +0.1834 | Target officially UNRESOLVED |

### Paired Statistical Hypothesis Tests on D3 $\Delta\text{Contacts}$:
* **B5 Local Specialist vs Direct B4:** $\Delta\text{MAE} = +4.80$ $[-1.64, 12.28]$ ($p = 0.178$); $\Delta r = -0.491$ ($p = 0.030$). B5 is significantly worse in correlation.
* **E2 Reconstructed vs Direct B4:** $\Delta\text{MAE} = +7.18$ $[-0.34, 14.76]$ ($p = 0.063$); $\Delta r = +0.337$ ($p = 0.210$). Reconstructed edge summation shows ranking correlation ($r = +0.357$) but suffers accumulated count offset.
* **B0 Zero-Change vs Direct B4:** $\Delta\text{MAE} = -5.69$ $[-9.88, -1.95]$ ($p = 0.001$). Under extreme fold shifts, zero change yields lower absolute error than non-conservative GBDT regression.

---

## 4. Mechanistic Edge Remodeling Analysis

1. **Inference Causality:** All candidate edges $e = (p_{\text{res}}, d_{\text{res}})$ are constructed strictly using WT coordinates and mutation identity. Zero mutant coordinates or future distances are used at inference time.
2. **Edge Baselines (Development 5-Fold Grouped CV, $N=26,254$ edges):**
   - **WT-Complex Grouped CV:**
     - Contact Loss: E3 Calibrated GBDT achieved AUROC = **0.796**, AUPRC = **0.712**, Brier = 0.200.
     - Contact Gain: E3 Calibrated GBDT achieved AUROC = **0.860**, AUPRC = **0.391**, Brier = 0.059.
   - **Homologous Family Grouped CV:**
     - Contact Loss: E3 AUROC = **0.672**, AUPRC = **0.518**.
     - Contact Gain: E3 AUROC = **0.786**, AUPRC = **0.277**.
3. **Edge-to-Count Summation:**
   - Summing predicted edge probabilities $E[\Delta\text{Contacts}] = \sum p_{\text{gain}} - \sum p_{\text{loss}}$ on development interfaces yielded MAE = 18.55 ($r = +0.273$), whereas direct count regression (B4) achieved MAE = 8.46 ($r = +0.653$).
   - Summing independent probabilities compounds variance across the 50–150 candidate edges per complex. While edge modeling offers residue-level mechanistic attribution, it does not improve aggregate count accuracy.

---

## 5. Local Perturbation Field Analysis

1. **Preregistered 8.0 Å Centroid Deformation:**
   - Under 5-fold WT-complex grouped CV: MAE = 0.822 Å, $\text{RMSE} = 1.221$ Å, **$R^2 = +0.484$**, **Pearson $r = +0.705$**.
   - Under 5-fold family-grouped CV: MAE = 1.056 Å, **$R^2 = +0.254$**, **Pearson $r = +0.507$**.
   - On strict sequence-unseen Benchmark D3: **Pearson $r = +0.691$**, **Spearman $\rho = +0.579$**.
2. **Multi-Shell Radial Profile:**
   - Deformation is physical and distance-dependent:
     - 0–4 Å Shell: WT-complex $r = +0.461$
     - 4–6 Å Shell: WT-complex $r = +0.474$
     - 8–12 Å Shell: WT-complex $r = +0.673$
     - 12–16 Å Shell: WT-complex $r = +0.524$
3. **Epistemic Uncertainty Quantification:**
   - 10-model bagged ensemble uncertainty $\sigma(x)$ strongly correlates with absolute prediction error: **Spearman $\rho = +0.563$ ($p = 5.37 \times 10^{-21}$)**.
   - Selective MAE on top 50% most confident cases reduces error by **58.7%** (MAE drops from 0.767 Å to 0.317 Å).
   - Top 25% most confident cases achieve MAE = 0.218 Å (71.6% reduction).

---

## 6. Minimal Multitask Modeling (M0 – M3)

Evaluating shared representation vs independent task heads:
* **M0 (Independent Specialists):** Deform MAE = 0.810 Å, $r = +0.690$; C$\alpha$ MAE = 0.273 Å, $r = +0.587$; Loss AUROC = 0.702.
* **M1 (Shared Trunk 2-Layer MLP):**
  - Equal Weights: Deform MAE = 1.014 Å, $r = +0.422$; C$\alpha$ MAE = 0.375 Å.
  - Geometry-Heavy: Deform MAE = 0.919 Å, $r = +0.573$; C$\alpha$ MAE = 0.313 Å.
  - Edge-Heavy: Deform MAE = 1.105 Å, $r = +0.304$.
* **M2 (Calibrated Shared Trunk):** Deform MAE = 1.089 Å, $r = +0.396$.
* **M3 (Uncertainty-Weighted Shared Trunk):** Deform MAE = 1.011 Å, $r = +0.428$.

**Scientific Takeaway:** The shared shallow trunk captures common representation ($r \approx 0.42 - 0.57$), but independent gradient boosting specialists (M0) remain superior. Per Section 9 instructions, deeper attention mechanisms or message passing are not justified and were not added.

---

## 7. Downstream $\Delta\Delta G$ Incremental-Value & Residual Analysis

Evaluated on the matched M3 experimental structure+$\Delta\Delta G$ cohort ($N=100$ pairs across 30 WT complexes, 5-Fold GroupKFold on `WT_PDB`):

| Model ID | Input Representation | MAE (kcal/mol) | RMSE (kcal/mol) | Capital $R^2$ | Pearson $r$ | Spearman $\rho$ | $\Delta\text{MAE}$ vs Chem | $p$-val MAE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Model A** | Chemistry Only (Ridge) | 1.51 | 1.95 | -0.355 | +0.104 | +0.014 | Baseline | N/A |
| **Model B** | WT Context Only (Ridge) | 1.38 | 1.95 | -0.352 | -0.077 | +0.158 | -0.13 [-0.48, +0.22] | 0.472 |
| **Model C** | Repaired Structural Perturbation | 1.36 | 1.81 | -0.164 | -0.290 | -0.354 | -0.15 [-0.52, +0.22] | 0.420 |
| **Model D** | Chemistry + WT Context | 1.73 | 2.13 | -0.611 | +0.103 | +0.041 | +0.22 [-0.07, +0.52] | 0.144 |
| **Model E** | Chemistry + Structural Perturb | 1.67 | 2.02 | -0.453 | +0.113 | +0.021 | +0.16 [-0.06, +0.38] | 0.148 |
| **Model F** | Chemistry + Context + Structure | 1.73 | 2.13 | -0.625 | +0.119 | +0.136 | +0.22 [-0.07, +0.52] | 0.142 |

### Prediction-Residual Test:
* We computed the chemistry-only residuals: $residual = y_{\Delta\Delta G} - \hat{y}_{\text{chem}}$.
* `internal_deformation_repaired` significantly correlates with chemistry residuals ($r = -0.230$, $p = 0.021$).
* However, in cross-validated regression predicting residuals from structural features, out-of-fold $R^2 = -0.348$.
* **Conclusion:** Structural perturbation contains genuine ranking/residual signal (and correlates with unexplained affinity variance), but under complex-held-out validation on $N=100$ pairs, adding structural features increases parameter variance, resulting in worse absolute MAE ($+0.16$ kcal/mol) and negative $R^2$. **Incremental predictive value is promising but not established.**

---

## 8. Categorical Status of Claims

Per Section 25 requirements:

### Demonstrated:
1. Corrected, Kabsch-aligned, single-assembly structural target definitions eliminate historical dataset artifacts.
2. Local geometric deformation (preregistered 8.0 Å internal deformation) generalizes across sequence-unseen folds (D3 $r = +0.691$, $\rho = +0.579$).
3. Candidate interface edge modeling provides genuine contact-loss ranking signal (D3 AUROC = 0.629, AUPRC = 0.686).
4. Epistemic uncertainty strongly correlates with absolute error ($\rho = +0.563$, $p < 10^{-20}$), enabling effective selective prediction.

### Promising but Not Established:
1. Mechanistic edge-to-count reconstruction: provides interpretable per-contact attribution, but variance accumulation makes it inferior to direct count regression for predicting net count changes.
2. Multitask structural learning: shared shallow trunks train stably, but do not outperform independent gradient boosting specialists.
3. Downstream $\Delta\Delta G$ incremental value: structural perturbation explains a fraction of chemistry residuals ($p=0.021$), but does not achieve statistically significant MAE reduction ($p=0.148$) or positive $R^2$ on the $N=100$ cohort.

### Not Demonstrated:
1. Reliable sequence-unseen contact-count prediction across diverse protein folds.
2. Reliable hydrogen-bond remodeling prediction (target is officially UNRESOLVED due to crystallographic resolution and hydration artifacts).
3. Positive $\Delta\Delta G$ $R^2$ under the strict complex-held-out M3 cohort.
4. Superiority to the permanently frozen historical Stage 76 champion ($R^2 = 0.3001$, $\text{RMSE} = 1.018$ kcal/mol).

---

## 9. Verification Gate Summary

1. Stage 10 Frozen Benchmark SHA-256: **VERIFIED (`51db0fa...`)**
2. Stage 16 Benchmark D2 SHA-256: **VERIFIED (`758fd9b...`)**
3. Stage 17 Benchmark D3 SHA-256: **VERIFIED (`8bffadd...`)**
4. Historical Stage 76 Champion: **VERIFIED INTACT**
5. All 85 structural tests in pytest suite: **85/85 PASSED (100%)**
6. Verification script `013_stage17_verification.py`: **ALL 6 GATES PASSED**
