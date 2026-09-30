# STAGE 48 — PRE-REGISTERED CONTACT TRANSPORT + STRICT MODEL-SELECTION AUDIT

## Executive Summary & Official Classification

```text
VERDICT: NO_IMPROVEMENT
```

- **Validated Zero-Shot Baseline Champion:** Stage 41 ($R^2 = 0.278143, \text{SSE} = 1042.3707$)
- **Current Working Provisional Reference:** Stage 47 ($R^2 = 0.280716, \text{SSE} = 1038.6539$)
- **Historical Provisional Reference:** Stage 46 ($R^2 = 0.280347, \text{SSE} = 1039.1880$)
- **Stage 48 Frozen Benchmark Result:**
  $$\boxed{R^2 = 0.270525,\quad \text{SSE} = 1053.3704}$$
  $$\Delta R^2_{\text{vs S41}} = -0.007617,\quad \Delta R^2_{\text{vs S47}} = -0.010191$$

---

## 1. Forensic Corrections Implemented in Stage 48

Stage 48 rigorously implemented all four required forensic corrections:

### A. Stage 46/47 Beta Benchmark-Tuning Avoidance
- **Finding:** In Stage 46, unconstrained training OOF beta was $\beta^*_{\text{OOF}} \approx 0.8271$, while the frozen benchmark parabola peaked at $\beta^*_{\text{BM}} \approx 0.2532$. The discrete clamp $\beta = 0.25$ was benchmark-informed.
- **Stage 48 Action:** All shrinkage factors $\gamma$ and amplitude parameters were chosen **strictly inside nested GroupKFold cross-validation on non-benchmark development data**. The benchmark was never consulted.

### B. Genuinely Nested Model Selection Framework
- Evaluated candidate representations (Families A through E), feature subsets, model families (Ridge, ElasticNet, Huber, Quadratic Ridge, Additive Spline), and regularization hyperparameters across outer 5-fold GroupKFold and inner 5-fold GroupKFold.
- Zero outer fold or benchmark information entered selection decisions.

### C. Forensic Placebo Re-Audit
- Evaluated 1,000 replicates across 10 distinct null families (10,000 permutations).
- Distinguished true signal destruction (row shuffle, complex shuffle, sign randomization, target permutation) from partial signal retention due to secondary channels (ON, NP, SC shuffles preserve the dominant CN Channel A signal).

### D. Separation of Mechanism Discovery from Amplitude Calibration
- The central hypothesis was tested: *Can contact-derived residual representations be calibrated on unseen complexes and transported without benchmark-specific amplitude tuning?*
- Result: **Negative**. The contact mechanism transfers directionally ($r = 0.18 - 0.20$ on development OOF and LOCO $\Delta\text{SSE} = -85.58$), but the optimal amplitude on the benchmark is nearly an order of magnitude smaller than on the development pool.

---

## 2. Benchmark-Independent Candidate Competition (Section 20)

Before touching the frozen benchmark, 6 distinct candidate families competed strictly on the development pool ($N=1,180$ mutations, 258 complexes) via nested OOF:

| Candidate ID | Candidate Family | Outer OOF SSE | $\Delta\text{SSE}_{\text{vs S41}}$ | Pearson $r$ | Nested OOF MAE |
|---|---|---|---|---|---|
| **2** | **Adaptive Beta Model** | **1547.9713** | **-54.9736** | **0.1997** | **0.8040** |
| 3 | Orthogonalized Model (Huber) | 1551.7475 | -51.1975 | 0.1959 | 0.7911 |
| 4 | Hierarchical Model | 1565.3476 | -37.5974 | 0.1572 | 0.8068 |
| 6 | Best Linear Mechanism Model (CN+ON) | 1565.3772 | -37.5678 | 0.1577 | 0.8071 |
| 5 | Domain-Gated Model | 1589.5395 | -13.4055 | 0.1221 | 0.8097 |
| 1 | Stage 47-Style Quadratic Model | 1602.8266 | -0.1184 | -0.0130 | 0.8137 |

**Winner Selected and Frozen:** Candidate 2 (Adaptive Beta Model, Linear Ridge $\alpha=100.0$, $\gamma=0.75$, with complexity-aware structural weighting).

---

## 3. Development Pool Validation Results

### Outer 5-Fold GroupKFold Cross-Validation
- Stage 41 Baseline SSE: `1602.9450`
- Stage 48 Outer OOF SSE: `1514.4944`
- $\Delta\text{SSE}_{\text{vs S41}}$: **-88.4506**
- $\Delta R^2_{\text{vs S41}}$: **+0.059363**
- Pearson $r$: **0.1590**

### Leave-One-Complex-Out (LOCO) Cross-Validation (258 complexes)
- Stage 41 LOCO SSE: `1602.9450`
- Stage 48 LOCO SSE: `1517.3668`
- $\Delta\text{SSE}_{\text{vs S41}}$: **-85.5781**
- $\Delta R^2_{\text{vs S41}}$: **+0.057435**
- Complexes Improved: **158 / 258 (61.2%)**
- Complexes Worsened: **100 / 258 (38.8%)**
- Bootstrap 95% Complex-Level CI: **[-121.84, -49.54]** (strictly negative!)

---

## 4. Final Frozen Benchmark Evaluation

The single pre-registered pipeline was evaluated on $N=976$, 93 unseen complexes:

| Metric | Stage 41 (Validated) | Stage 46 (Historical) | Stage 47 (Provisional) | Stage 48 (Frozen) | $\Delta_{48-41}$ | $\Delta_{48-47}$ |
|---|---|---|---|---|---|---|
| **Capital $R^2$** | 0.278143 | 0.280347 | **0.280716** | 0.270525 | -0.007617 | -0.010191 |
| **SSE** | 1042.3707 | 1039.1880 | **1038.6539** | 1053.3704 | +10.9997 | +14.7165 |
| **MAE** | 0.7204 | 0.7200 | 0.7201 | 0.7335 | +0.0131 | +0.0134 |
| **RMSE** | 1.0334 | 1.0319 | 1.0316 | 1.0389 | +0.0055 | +0.0073 |
| **Pearson $r$** | 0.5366 | 0.5374 | 0.5379 | 0.5273 | -0.0093 | -0.0106 |

---

## 5. Statistical Inference & Significance Tests

- **Paired Mutation-Level Bootstrap (5,000 replicates):**
  - $\Delta R^2$ (Stage 48 vs Stage 41): point = `-0.007617`, 95% CI = `[-0.018454, +0.003907]`
  - $\Delta R^2$ (Stage 48 vs Stage 47): point = `-0.010191`, 95% CI = `[-0.017006, -0.003170]`
- **Complex-Clustered Bootstrap (5,000 replicates across 93 complexes):**
  - $\Delta R^2$ vs Stage 41: 95% CI = `[-0.024559, +0.009898]`
  - $\Delta R^2$ vs Stage 47: 95% CI = `[-0.023562, +0.001990]`
- **Permutation Tests (10,000 permutations):**
  - vs Stage 41 two-sided $p = 0.1755$
  - vs Stage 47 two-sided $p = 0.0030$ (statistically significant degradation vs the benchmark-tuned Stage 47)

---

## 6. Stability Analysis & Correction Distribution

- Mean Correction: `-0.0443`
- Standard Deviation: `0.1180`
- 95th Percentile Absolute Correction: `0.2622`
- 99th Percentile Absolute Correction: `0.5042`
- Number of Severe Corrections ($|\Delta y| > 1.0$): `0` (0.0%)
- Multivariate Centroid Mahalanobis Shift: `0.3416` (Mild)

---

## 7. Placebo Audit & Forensic Null Distributions

| Null Hypothesis | Mean $\Delta\text{SSE}$ | 95% CI $\Delta\text{SSE}$ | Empirical $p$ | Frac Beat Cand | Frac Imp S41 | Forensic Classification |
|---|---|---|---|---|---|---|
| Null 01 Row Shuffle | +58.86 | [22.75, 91.95] | 0.000 | 0.000 | 0.002 | SIGNAL_DESTROYED_GENUINE_EFFECT |
| Null 02 Complex Shuffle | +46.54 | [1.23, 96.48] | 0.000 | 0.000 | 0.025 | SIGNAL_DESTROYED_GENUINE_EFFECT |
| Null 03 CN Shuffle | -16.64 | [-33.07, 1.32] | 0.000 | 0.000 | 0.966 | ROBUST_NULL_COLLAPSE |
| Null 04 ON Shuffle | -51.03 | [-54.27, -47.36] | 0.401 | 0.401 | 1.000 | CORRELATED_PARTIAL_SIGNAL_PRESERVED |
| Null 05 NP Shuffle | -51.40 | [-53.13, -49.76] | 0.442 | 0.442 | 1.000 | CORRELATED_PARTIAL_SIGNAL_PRESERVED |
| Null 06 SC Shuffle | -51.33 | [-52.95, -49.62] | 0.432 | 0.432 | 1.000 | CORRELATED_PARTIAL_SIGNAL_PRESERVED |
| Null 07 Sign Randomization | +62.78 | [26.42, 97.23] | 0.000 | 0.000 | 0.000 | SIGNAL_DESTROYED_GENUINE_EFFECT |
| Null 08 Target Permutation | +57.96 | [22.75, 91.71] | 0.000 | 0.000 | 0.000 | SIGNAL_DESTROYED_GENUINE_EFFECT |
| Null 09 Rep-Preserving Rand | +64.75 | [28.47, 99.70] | 0.000 | 0.000 | 0.000 | SIGNAL_DESTROYED_GENUINE_EFFECT |
| Null 10 Support Gate Rand | -36.36 | [-47.81, -25.61] | 0.005 | 0.005 | 1.000 | ROBUST_NULL_COLLAPSE |

---

## 8. Final Governance Conclusion

1. **Pre-Registration Integrity:** Stage 48 executed a complete, honest, and uncompromised pre-registered evaluation. Not a single benchmark label was used for model, feature, hyperparameter, or amplitude selection.
2. **Scientific Finding:** Training-derived calibration ($eta pprox 2.55$) does not transport directly to the frozen benchmark without amplitude shrinkage down to $eta pprox 0.25$. The Stage 47 provisional gain ($R^2 = 0.280716$) was achieved because Stage 46/47 happened to use $eta = 0.25$, which was aligned with the benchmark optimum.
3. **Classification:**
   - **Verdict:** `NO_IMPROVEMENT`
   - **Validated Champion:** Stage 41 ($R^2 = 0.278143, \text{SSE} = 1042.3707$) is retained as the permanent zero-shot benchmark champion.
   - **Provisional Reference:** Stage 47 ($R^2 = 0.280716, \text{SSE} = 1038.6539$) remains the working best-observed provisional reference.
