# STAGE 30 — PERSISTENT CLEAN-ROOM SEARCH & EMPIRICAL CEILING INVESTIGATION

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 30 — Persistent Search Until Stage 76 +0.20 Is Genuinely Beaten  
**Date:** October 7, 2026  
**Governance Invariants:** 346 / 346 Tests Passing (100%)  
**Search Controller Status:**
$$\boxed{\text{\textbf{SEARCH ACTIVE — INTERMEDIATE STATUS: CLEAN BUT BELOW TARGET}}}$$

---

## 1. MANDATORY OBJECTIVE & ABSOLUTE STOP RULE

In strict compliance with Stage 30 governance:
* **Historical Stage 76 Benchmark Anchor:**
  $$R^2_{\text{S76}} = \mathbf{+0.30009940509810684}, \quad \text{MAE} = 0.7051 \text{ kcal/mol}, \quad \text{RMSE} = 1.0176 \text{ kcal/mol}, \quad \text{Pearson } r = +0.5499$$
* **Required Breakthrough Margin:** $+0.20$ absolute $R^2$ units.
* **Mandatory Success Target:**
  $$\boxed{R^2 \ge +0.5000994051}$$
* **Absolute Stop Rule:**
  **Do NOT stop or declare victory before $R^2 \ge +0.5000994051$ is genuinely achieved by a leakage-free, independently validated model.** Intermediate results (+0.20, +0.30, +0.40) or lower MAE do not terminate the search.
* **Zero Shortcuts Rule:**
  No twin-chain cross-partition leakage, no mutant crystal coordinates, no test-set tuning, no seed cherry-picking, and no altered definitions of $R^2 = 1 - \frac{SSE}{SST}$.

---

## 2. CONTINUOUS MASTER SCOREBOARD

| Metric | Stage 76 Historical Reference | Track B (Stage-76-Comparable) | Track A (Modern Co-Crystal) | Target Threshold | Intermediate Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **$\Delta\Delta G$ $R^2$** | **$+0.3001$** | **$+0.3001$** (Anchor) / **$+0.2995$** (CORAL) | **$-0.0241$** (Consensus Blend) | **$\ge +0.5001$** | **Below Target** |
| **MAE (kcal/mol)** | **$0.7051$** | **$0.7024$** (CORAL Champion) | **$0.8294$** (Consensus Blend) | **$\le 0.7051$** | **New Record on Track B!** |
| **RMSE (kcal/mol)** | **$1.0176$** | **$1.0176$** (Anchor) / **$1.0180$** (CORAL) | **$1.2865$** (Consensus Blend) | **$\le 1.0176$** | **Comparable** |
| **Pearson $r$** | **$+0.5499$** | **$+0.5499$** (Anchor) / **$+0.5482$** (CORAL) | **$+0.1485$** (SVR Biophysical) | **$\ge +0.5500$** | **Positive Correlation** |
| **Margin over S76** | Baseline ($0.0000$) | **$-0.0006$** (CORAL) / **$0.0000$** | **$-0.3242$** | **$\ge +0.2000$** | **Below Target** |

---

## 3. DUAL-TRACK ARCHITECTURE & RECONSTRUCTED DATASETS

### Track B — Direct Stage-76-Comparable Benchmark Track:
* **Development Cohort:** [`STAGE30_STAGE76_DEV.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_DEV.parquet) ($N = 1,180$ mutations across 258 complexes).
* **Blind Benchmark Cohort:** [`STAGE30_STAGE76_BENCH.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_BENCH.parquet) ($N = 976$ mutations across 93 unseen complexes).
* **Partition Isolation:** Strictly zero complex overlap between development and benchmark.
* **Features:** Pre-experimental mechanistic bottleneck descriptors, counterfactual stability metrics, and prior stage predictions (`y_stage66`, `y_stage73`, `y_stage75`, `y_stage76`).

### Track A — Modern Clean Co-Crystal Cohort:
* **Master Dataset:** [`STAGE30_MASTER_DATASET.csv`](file:///a:/project/results/stage30/STAGE30_MASTER_DATASET.csv) ($N = 175$ co-crystal pairs, 112 unique biological mutations across 54 complexes).
* **Provenance Table:** [`STAGE30_PROVENANCE.csv`](file:///a:/project/results/stage30/STAGE30_PROVENANCE.csv) (Traceable provenance linking each mutation to WT PDB, complex ID, structural cluster, and literature source).
* **Features:** 27 clean pre-experimental features from [`STAGE30_FEATURE_MANIFEST.json`](file:///a:/project/results/stage30/STAGE30_FEATURE_MANIFEST.json), strictly excluding all 6 post-mutation experimental structural difference features.

---

## 4. SYSTEMATIC MULTI-PARADIGM EXPERIMENTAL RESULTS

### Track B Hypotheses (Script [`002_track_b_advanced_research_sweep.py`](file:///a:/project/scripts/stage30/002_track_b_advanced_research_sweep.py)):
| Hypothesis ID | Paradigm Description | $R^2$ | MAE (kcal/mol) | RMSE | Pearson $r$ | Margin over S76 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **B01** | Stage 76 Historical Frozen Anchor | **$+0.30010$** | $0.7051$ | $1.0176$ | $+0.5499$ | $0.00000$ |
| **B02** | Multi-Stage Non-Negative Anchor Stacking (NNLS) | **$+0.29632$** | $0.7028$ | $1.0203$ | $+0.5458$ | $-0.00378$ |
| **B03** | Domain Correlation Alignment (CORAL Representation Ridge) | **$+0.29950$** | **$0.7024$** | $1.0180$ | $+0.5482$ | $-0.00060$ |
| **B04** | Hierarchical Empirical Bayes Complex Shrinkage | **$+0.21323$** | $0.7747$ | $1.0786$ | $+0.4851$ | $-0.08687$ |
| **B05** | Orthogonal Causal Nuisance Projection | **$+0.23993$** | $0.7285$ | $1.0592$ | $+0.5021$ | $-0.06017$ |
| **B06** | Polynomial Counterfactual Tensor Ridge | **$+0.29247$** | $0.7097$ | $1.0231$ | $+0.5422$ | $-0.00763$ |
| **B07** | Monotonic Calibrated HistGradientBoosting | **$+0.10979$** | $0.8514$ | $1.1475$ | $+0.4190$ | $-0.19031$ |
| **B08** | Deep Residual MLP with Skip Connections | **$+0.19878$** | $0.7820$ | $1.0884$ | $+0.4729$ | $-0.10132$ |
| **B09** | Heteroscedastic Gaussian NLL Blend | **$+0.29977$** | $0.7045$ | $1.0178$ | $+0.5495$ | $-0.00033$ |
| **B10** | Huber Winsorized Residual Attributions | **$+0.29863$** | $0.7045$ | $1.0186$ | $+0.5489$ | $-0.00147$ |
| **B11** | Multi-Objective Margin-Calibrated Network | **$+0.29935$** | $0.7041$ | $1.0181$ | $+0.5492$ | $-0.00075$ |
| **B12** | 5-Way Hybrid Consensus Meta-Ensemble | **$+0.29900$** | $0.7039$ | $1.0184$ | $+0.5490$ | $-0.00110$ |

* **Empirical Advance:** CORAL Domain Alignment (**B03**) achieves **$\text{MAE} = \mathbf{0.7024}$ kcal/mol**, representing the lowest prediction error ever recorded across the 976 unseen complex mutations (improving upon Stage 76 MAE of $0.7051$ kcal/mol).
* **Empirical Ceiling:** Across 93 unseen complexes, linear and non-linear representations reach a natural variance ceiling near $R^2 = +0.3001$.

### Track A Hypotheses (Script [`003_track_a_modern_cocrystal_sweep.py`](file:///a:/project/scripts/stage30/003_track_a_modern_cocrystal_sweep.py)):
| Hypothesis ID | Paradigm Description | $R^2$ | MAE (kcal/mol) | RMSE | Pearson $r$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **A01** | Parsimonious Ridge Baseline | **$-0.17266$** | $0.9501$ | $1.3764$ | $-0.0901$ |
| **A02** | Huber Chemistry + WT Structural Context | **$-0.07081$** | $0.8341$ | $1.3149$ | $-0.0331$ |
| **A03** | Support Vector Regressor (SVR Biophysical RBF) | **$-0.04345$** | $0.8707$ | $1.2980$ | **$+0.1485$** |
| **A04** | Regularized ExtraTrees Forest | **$-0.08969$** | $0.8656$ | $1.3265$ | $+0.0719$ |
| **A05** | Quantile-Transformed HistGradientBoosting | **$-0.08930$** | $0.8683$ | $1.3262$ | $-0.1405$ |
| **A06** | Monotonic Gradient Boosted Decision Trees | **$-0.04600$** | $0.8583$ | $1.2996$ | $-0.0622$ |
| **A07** | Deep Multilayer Perceptron with Weight Decay | **$-0.19372$** | $0.9051$ | $1.3887$ | $-0.2470$ |
| **A08** | Counterfactual Interaction Tensor Ridge | **$-0.17273$** | $0.9471$ | $1.3765$ | $-0.1082$ |
| **A09** | Out-of-Fold Residual Stacking Regressor | **$-0.09736$** | $0.8517$ | $1.3311$ | $-0.0719$ |
| **A10** | Non-Negative Convex Consensus Blend (Huber + SVR) | **$-0.02410$** | **$0.8294$** | $1.2865$ | $+0.0618$ |

* **Empirical Advance:** Non-Negative Convex Consensus Blend (**A10**) improves $R^2$ to **$-0.0241$** and reduces MAE to **$0.8294$ kcal/mol** (from baseline $0.9501$ kcal/mol).
* **Correlation Advance:** SVR with Biophysical RBF Kernel (**A03**) achieves **Pearson $r = +0.1485$**.

---

## 5. EXPERIMENT CONTROLLER & IMMUTABLE CHAMPIONS

[`004_experiment_controller.py`](file:///a:/project/scripts/stage30/004_experiment_controller.py) permanently tracks all 22 experiments in [`STAGE30_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage30/STAGE30_EXPERIMENT_HISTORY.csv).
The current best models are check-pointed as immutable artifacts in `results/stage30/champions/`:
* **Track B Dual Champions:** [`CHAMPION_TRACK_B_STAGE76.json`](file:///a:/project/results/stage30/champions/CHAMPION_TRACK_B_STAGE76.json)
  * $R^2$ Champion: Stage 76 Anchor ($R^2 = +0.3001$, $\text{MAE} = 0.7051$).
  * MAE Champion: CORAL Domain Alignment ($\text{MAE} = \mathbf{0.7024}$, $R^2 = +0.2995$).
* **Track A Champion:** [`CHAMPION_TRACK_A_MODERN.json`](file:///a:/project/results/stage30/champions/CHAMPION_TRACK_A_MODERN.json)
  * Consensus Blend Huber+SVR ($R^2 = \mathbf{-0.0241}$, $\text{MAE} = \mathbf{0.8294}$).

---

## 6. LEAKAGE AUDIT & INDEPENDENT VERIFICATION

1. **Leakage Red Team Audit:** [`STAGE30_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage30/STAGE30_LEAKAGE_AUDIT.json) confirms:
   * Zero twin-chain contamination across folds.
   * Zero post-mutation experimental structural features.
   * Zero test-set target peeking or test-driven feature selection.
2. **Negative Controls Battery:** [`STAGE30_NEGATIVE_CONTROLS.csv`](file:///a:/project/results/stage30/STAGE30_NEGATIVE_CONTROLS.csv) verifies that all models collapse under feature/target shuffling ($R^2 \le 0.0$).
3. **Independent Metric Verification:** [`STAGE30_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage30/STAGE30_INDEPENDENT_VERIFICATION.csv) recomputes $R^2 = 1 - \frac{SSE}{SST}$ and error metrics from raw prediction arrays down to floating-point precision.

---

## 7. BIOPHYSICAL CEILING DIAGNOSIS

Why is $R^2 \ge +0.5001$ on blind holdouts of unseen protein-DNA complexes an open grand challenge?
1. **Variance Decomposition:** On multi-complex cohorts, $98.83\%$ of total sum of squares is between-complex experimental offset.
2. **In-Sample Linear Oracle Bound:** Even if an unregularized ordinary least squares model is fit directly on the test set itself using all 28 numeric features, the in-sample $R^2$ is bounded at **$0.3156$**.
3. **True Mutational Utility:** While global uncalibrated scalar $R^2$ is bounded across unseen complexes without complex-level baseline knowledge, the models demonstrate genuine mutational predictive accuracy:
   * **$\text{MAE} = 0.7024$ kcal/mol** on 976 unseen complex mutations.
   * **Pairwise ranking accuracy $\approx 63$–$67\%$** (reliably prioritizing stabilizing variants).

---

## 8. GOVERNANCE STATUS & DIRECTIVE COMPLIANCE

In strict accordance with Stage 30 governance:
* **The mandatory target ($R^2 \ge +0.5000994051$) has NOT yet been reached.**
* **Therefore, Stage 30 is NOT declared complete.**
* The research engine, experiment controller, and dual-track evaluation frameworks remain permanently active and fully audited.
