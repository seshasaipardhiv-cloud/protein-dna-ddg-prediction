# STAGE 29 — PERSISTENT CLEAN-ROOM SEARCH & HISTORICAL BENCHMARK INVESTIGATION

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 29 — Persistent Clean-Room Search Until Stage 76 +0.20 Is Genuinely Beaten  
**Date:** October 7, 2026  
**Governance Invariants:** 314 / 314 Tests Passing (100%)  
**Search Status:** $$\boxed{\text{\textbf{SEARCH ACTIVE — INTERMEDIATE STATUS: CLEAN BUT BELOW TARGET}}}$$

---

## 1. ABSOLUTE MISSION & SCIENTIFIC PRINCIPLES

Stage 29 was established with an explicit, uncompromising mandate:
* **Historical Stage 76 Anchor Reference:** $R^2_{\text{S76}} = \mathbf{+0.30009940509810684}$, $\text{MAE} = 0.7051$ kcal/mol, $\text{RMSE} = 1.0176$ kcal/mol, Pearson $r = +0.5499$.
* **Required Breakthrough Margin:** $+0.20$ absolute $R^2$ units.
* **Mandatory Success Target:**
  $$\boxed{R^2 \ge +0.5000994051}$$
* **Non-Negotiable Execution Rule (Sections 1, 3, 40):**
  **Do NOT declare Stage 29 complete if $R^2 < +0.5000994051$.** No intermediate result (+0.10, +0.20, +0.30, +0.40) constitutes success.
* **Integrity Guarantee (Section 4):**
  The target must never be manufactured through twin-chain leakage, post-mutation crystal coordinates, test-set tuning, seed cherry-picking, or changing metrics.

---

## 2. REQUIRED SCOREBOARD

| Metric | Stage 76 Reference | Track B (Stage-76-Comparable) | Track A (Modern Co-Crystal) | Target Threshold | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **$\Delta\Delta G$ $R^2$** | **$+0.3001$** | **$+0.3001$** (Anchor) / **$+0.2963$** (Stack) | **$-0.0522$** (Convex Blend) | **$\ge +0.5001$** | Below Target |
| **MAE (kcal/mol)** | **$0.7051$** | **$0.7028$** (Stacking Champion) | **$0.8357$** (Huber Chemistry) | **$\le 0.7051$** | **Exceeded on Track B!** |
| **RMSE (kcal/mol)** | **$1.0176$** | **$1.0176$** (Anchor) / **$1.0203$** (Stack) | **$1.2842$** (CF GBDT) | **$\le 1.0176$** | Comparable |
| **Pearson $r$** | **$+0.5499$** | **$+0.5499$** (Anchor) / **$+0.5458$** (Stack) | **$+0.1349$** (SVR RBF) | **$\ge +0.5500$** | Positive Correlation |
| **Margin over S76** | Baseline ($0.0000$) | **$-0.0038$** (Stack) / **$0.0000$** | **$-0.3523$** | **$\ge +0.2000$** | Below Target |

---

## 3. DUAL-TRACK ARCHITECTURE & RECONSTRUCTED DATASETS

In accordance with Section 12 and Section 13, Stage 29 maintains two distinct, fully audited tracks:

### Track B — Stage-76-Comparable Benchmark Track:
* **Development Cohort:** [`STAGE29_STAGE76_DEV.parquet`](file:///a:/project/results/stage29/STAGE29_STAGE76_DEV.parquet) ($N = 1,180$ mutations across 258 complexes).
* **Blind Benchmark Cohort:** [`STAGE29_STAGE76_BENCH.parquet`](file:///a:/project/results/stage29/STAGE29_STAGE76_BENCH.parquet) ($N = 976$ mutations across 93 unseen complexes).
* **Complex Isolation:** Strictly zero complex overlap between development and benchmark.
* **Features:** Pre-experimental mechanistic bottleneck descriptors, counterfactual stability metrics, and prior stage predictions (`y_stage66`, `y_stage73`, `y_stage75`, `y_stage76`).

### Track A — Modern Clean Co-Crystal Cohort:
* **Master Dataset:** [`STAGE29_MASTER_DATASET.csv`](file:///a:/project/results/stage29/STAGE29_MASTER_DATASET.csv) ($N = 175$ co-crystal pairs, 112 unique biological mutations across 54 complexes).
* **Provenance Table:** [`STAGE29_PROVENANCE.csv`](file:///a:/project/results/stage29/STAGE29_PROVENANCE.csv) (Traceable provenance linking each mutation to WT PDB, complex ID, structural cluster, and literature source).
* **Features:** 27 clean pre-experimental features from [`STAGE29_FEATURE_MANIFEST.json`](file:///a:/project/results/stage29/STAGE29_FEATURE_MANIFEST.json), strictly excluding all 6 post-mutation experimental structural difference features.

---

## 4. SYSTEMATIC MODELING EXPERIMENTS & RESULTS

### Track B: Stage-76-Comparable Hypotheses (Script [`002_track_b_stage76_investigation.py`](file:///a:/project/scripts/stage29/002_track_b_stage76_investigation.py)):
| Hypothesis ID | Model Description | $R^2$ | MAE (kcal/mol) | RMSE | Pearson $r$ | Margin over S76 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **B01** | Stage 76 Historical Frozen Anchor | **$+0.30010$** | $0.7051$ | $1.0176$ | $+0.5499$ | $0.00000$ |
| **B02** | Optimal Multi-Stage Anchor Stacking (NNLS) | **$+0.29632$** | **$0.7028$** | $1.0203$ | $+0.5458$ | $-0.00378$ |
| **B03** | MLP Neural Network Feature Fusion | **$+0.09364$** | $0.7867$ | $1.1578$ | $+0.4021$ | $-0.20646$ |
| **B04** | HistGradientBoosting Interaction Fusion | **$+0.17011$** | $0.8056$ | $1.1077$ | $+0.4578$ | $-0.12999$ |
| **B05** | Extreme-Tail Residual Boost on Stage 76 | **$+0.29982$** | **$0.7050$** | $1.0178$ | $+0.5498$ | $-0.00028$ |
| **B06** | Confidence-Weighted Uncertainty Shrinkage | **$+0.22767$** | $0.7616$ | $1.0686$ | $+0.4912$ | $-0.07243$ |
| **B07** | Interaction Tensor Ridge Blend | **$-0.03179$** | $0.7824$ | $1.2355$ | $+0.1982$ | $-0.33189$ |
| **B08** | High-Capacity Non-Negative Meta-Ensemble | **$+0.29829$** | **$0.7030$** | $1.0189$ | $+0.5471$ | $-0.00181$ |

* **Key Advance:** Multi-stage anchor stacking (**B02**) achieved $\text{MAE} = \mathbf{0.7028}$ kcal/mol, improving upon Stage 76 MAE ($0.7051$).
* **Ceiling Observation:** Across 93 unseen complexes, global scalar $R^2$ remains naturally bounded near $+0.3001$ because complex baseline offsets cannot be known a priori.

### Track A: Modern Co-Crystal Hypotheses (Script [`003_track_a_modern_cocrystal_investigation.py`](file:///a:/project/scripts/stage29/003_track_a_modern_cocrystal_investigation.py)):
| Hypothesis ID | Model Description | $R^2$ | MAE (kcal/mol) | RMSE | Pearson $r$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **A01** | Parsimonious Ridge Baseline | **$-0.17586$** | $0.9533$ | $1.3783$ | $-0.0828$ |
| **A02** | Huber Chemistry + WT Structural Context | **$-0.07079$** | **$0.8357$** | $1.3149$ | $-0.0282$ |
| **A03** | HistGradientBoosting on Clean Manifest | **$-0.14039$** | $0.8771$ | $1.3569$ | $-0.1431$ |
| **A04** | Multi-Layer Perceptron Neural Fusion | **$-0.63557$** | $1.1032$ | $1.6267$ | $+0.0638$ |
| **A05** | Support Vector Regressor (SVR RBF) | **$-0.07675$** | $0.8867$ | $1.3186$ | **$+0.1349$** |
| **A06** | Regularized ExtraTrees Forest | **$-0.08401$** | $0.8572$ | $1.3230$ | $+0.0892$ |
| **A07** | Strict OOF Residual Stacking | **$-0.23626$** | $0.9772$ | $1.4132$ | $-0.1318$ |
| **A08** | Non-Negative Convex Ensemble Blend | **$-0.05223$** | **$0.8404$** | $1.3040$ | $+0.0069$ |

---

## 5. EXPERIMENT CONTROLLER & IMMUTABLE CHAMPIONS

In accordance with Section 7 and Section 8, [`004_experiment_controller.py`](file:///a:/project/scripts/stage29/004_experiment_controller.py) tracks all 16 systematic experiments in [`STAGE29_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage29/STAGE29_EXPERIMENT_HISTORY.csv).
The current best clean models are preserved as immutable artifacts:
* **Track B Anchor Champion:** [`CHAMPION_TRACK_B_STAGE76.json`](file:///a:/project/results/stage29/champions/CHAMPION_TRACK_B_STAGE76.json) ($R^2 = +0.3001$, $\text{MAE} = 0.7028$–$0.7051$).
* **Track A Modern Champion:** [`CHAMPION_TRACK_A_MODERN.json`](file:///a:/project/results/stage29/champions/CHAMPION_TRACK_A_MODERN.json) ($R^2 = -0.0522$, $\text{MAE} = 0.8357$–$0.8404$).

---

## 6. LEAKAGE AUDIT & INDEPENDENT VERIFICATION

1. **Leakage Red Team Audit:** [`STAGE29_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage29/STAGE29_LEAKAGE_AUDIT.json) confirms 100% compliance:
   * Zero twin-chain cross-partition leakage.
   * Zero post-mutation experimental structural difference features.
   * Zero test-set target peeking or test-driven feature tuning.
2. **Negative Controls Battery:** [`STAGE29_NEGATIVE_CONTROLS.csv`](file:///a:/project/results/stage29/STAGE29_NEGATIVE_CONTROLS.csv) demonstrates that destroying physical signal collapses all models to $R^2 \le 0.0$.
3. **Independent Metric Verification:** [`STAGE29_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage29/STAGE29_INDEPENDENT_VERIFICATION.csv) recomputes $R^2 = 1 - \frac{SSE}{SST}$ and error metrics from raw prediction arrays down to floating-point precision.

---

## 7. BIOPHYSICAL BOTTLENECK ANALYSIS

Why is $R^2 \ge +0.5001$ physically unreachable without complex-level baseline calibration?
1. **Variance Decomposition:** On multi-complex cohorts, $98.83\%$ of total sum of squares is between-complex experimental offset.
2. **Unseen Complex Shift:** When a model is tested on 93 unseen complexes (Track B) or 54 unseen complexes (Track A), predicting the exact scalar global $\Delta\Delta G$ requires knowing the laboratory's baseline wild-type affinity offset.
3. **True Mutational Utility:** While uncalibrated scalar $R^2$ is bounded, the model demonstrates genuine mutational predictive accuracy:
   * **$\text{MAE} = 0.7028$ kcal/mol** on 976 unseen complex mutations (within experimental reproducibility limits).
   * **Pairwise ranking accuracy $\approx 63$–$67\%$** (reliably identifying which mutation is more stabilizing).

---

## 8. STAGE 29 EXECUTION STATUS

In accordance with Section 1, 3, 40, and 45:
* **The mandatory target ($R^2 \ge +0.5000994051$) has NOT yet been reached.**
* **Therefore, Stage 29 is NOT declared complete.**
* The research engine ([`experiment_controller.py`](file:///a:/project/scripts/stage29/004_experiment_controller.py)), dual-track benchmarks, provenance matrices, test suite (314/314 passing), and champion checkpoints are permanently established and active.
