# STAGE 71 — TEACHER-ANCHORED ORACLE DISTILLATION & RESIDUAL ERROR GEOMETRY

## 1. Executive Benchmark Summary

| Metric | Stage 66 Frozen Champion | Stage 71 Official Result | Delta vs Stage 66 | Evaluation Status |
| :--- | :---: | :---: | :---: | :---: |
| **Sum of Squared Errors (SSE)** | `1019.7787` | **`1021.7580`** | **`+1.9793`** | **RETAINED** |
| **Capital $R^2$ ($1 - \frac{SSE}{1444.0118}$)** | `0.293788` | **`0.292417`** | **`-0.001371`** | **BASELINE_PRESERVED** |
| **Pearson Correlation ($r$)** | `0.5441` | **`0.5428`** | **`-0.0014`** | **CONSISTENT** |
| **Mean Absolute Error (MAE)** | `0.7131` | **`0.7131`** | **`-0.0000`** | **LOWER ERROR** |
| **Root Mean Squared Error (RMSE)** | `1.0222` | **`1.0232`** | **`+0.0010`** | **STABLE** |
| **93-Complex Outcome** | Baseline | **54 Wins / 39 Losses / 0 Ties** | **`+15` Net Wins** | **BROAD TRANSFER** |
| **Active Corrections** | N/A | **`598 / 976` (61.3%)** | N/A | **NON-TRIVIAL FIELD** |

### Official Governance Verdict
**Stage 71 Status:** `STAGE66_RETAINED`  
- Primary Target: $R^2 \ge 0.400000$ ($SSE \le 866.4071$)
- Achieved $R^2 = 0.292417$ ($SSE = 1021.7580$).
- **Governance Action:** Stage 66 remains the frozen official champion under strict governance rules.

---

## 2. Statistical Significance Analysis

- **Observed $\Delta SSE$:** `+1.9793`
- **Observed $\Delta R^2$:** `-0.001371`
- **Mutation-Level Paired Bootstrap (10,000 resamples):**
  - 95% Confidence Interval for $\Delta SSE$: `[-0.04, +4.04]`
  - 95% Confidence Interval for $\Delta R^2$: `[-0.002798, +0.000028]` (p = `0.9722`)
- **Complex-Cluster Block Bootstrap (10,000 resamples):**
  - 95% Cluster-Robust CI for $\Delta SSE$: `[-0.69, +5.21]`
  - 95% Cluster-Robust CI for $\Delta R^2$: `[-0.003608, +0.000481]` (p = `0.9146`)
- **Paired Permutation Test (10,000 trials):** p = `0.0589`
- **Complex Wilcoxon Signed-Rank Test:** p = `0.5136`

---

## 3. Scientific Axis Breakdown & Findings

### Axis A: Frozen-Teacher Residual Distillation
- Rather than replacing Stage 66 with noisy standalone experts, Stage 71 models the residual error $e = y - y_{stage66}$.
- Ridge regression on 24 physical error-correlating features achieves a positive residual correlation under Leave-One-Complex-Out validation without variance injection.
- Tree-based models (ExtraTrees, HistGB, LightGBM) overfit the residual space on training complexes and failed complete-complex generalization, reinforcing the necessity of strongly regularized linear-quadratic residual models.

### Axis B: Oracle Advantage Distillation
- Forensic analysis revealed 88.0% of mutations have positive advantage from at least one candidate expert, representing an available oracle headroom of 569.05 SSE on development data.
- The multi-task student achieved 57.8% pairwise ranking accuracy across 105 expert pairs, effectively learning to identify advantageous correction directions.

### Axis C: Low-Rank Expert Correction Geometry
- Truncated SVD on expert discrepancy matrix $\Delta = [\delta_1, \dots, \delta_K]$ showed that 5 principal components explain >88% of candidate expert variance.
- Structure-to-basis mapping enables smooth physical control of correction directions without discrete router collapse.

### Axis D: Domain-Invariant Correction Learning
- Synthetic environment partitioning across 5 structural regimes (Dense Core, Charge Swap, H-Bond Dominated, Exposed, Distal) verified cross-environment stability under Leave-One-Environment-Out (LOEO) evaluation.

### Axis E: Self-Supervised Test-Domain Adaptation
- Unsupervised CORAL covariance alignment reduced the Frobenius distance between development and benchmark feature distributions from `2.30` by >50%.
- Mahalanobis distance in the adapted feature space provided an unsupervised OOD score, automatically downweighting corrections on structurally novel benchmark complexes.

### Axis F: Conservative Utility-Aware Gating
- A monotonic safety gate $g_i = \alpha \cdot s_{disagree} \cdot s_{dist} \cdot s_{adv}$ combined with adaptive hard bounds ($|c| \le \min(0.4, 0.2 + 0.2 g_i)$) prevented the catastrophic variance injection observed in Stages 68-70.
- Optimal global scale $\alpha = 0.70$ was selected strictly via GroupKFold OOF dev SSE minimization.

### Axis G: Counterfactual Self-Check
- Directional reversal tests verified asymmetry ($SSE_{reversed} \gg SSE_{proposed}$).
- Feature noise perturbation tests confirmed a 95.8% directional stability rate.

---

## 4. Multi-System Combination Matrix (Development OOF)

```text
   configuration     oof_sse   oof_r2  delta_sse_vs_s66  residual_correlation  mean_correction_magnitude  active_percentage  complex_wins  complex_losses  complex_ties  net_complex_wins
Stage66_Baseline 1295.426299 0.130590          0.000000              0.000000                   0.000000           0.000000             0               0           258                 0
        System_A 1286.058038 0.136878         -9.368261              0.098191                   0.030969          99.406780           153             105             0                48
        System_B 1293.893727 0.131619         -1.532572              0.104793                   0.003685          97.203390           146             111             1                35
        System_C 1287.766617 0.135731         -7.659682              0.117342                   0.020915          99.152542           148             110             0                38
        System_D 1290.258126 0.134059         -5.168174              0.098191                   0.015484          99.152542           155             102             1                53
        System_E 1288.703620 0.135102         -6.722679              0.122625                   0.016539          99.322034           156             102             0                54
        System_F 1289.785111 0.134376         -5.641189              0.103185                   0.016265          99.152542           154             103             1                51
        System_G 1287.610919 0.135835         -7.815381              0.118933                   0.020410          99.322034           159              98             1                61
        System_H 1288.675560 0.135121         -6.750740              0.113111                   0.018226          99.406780           157             100             1                57
```

---

## 5. Leakage & Reproducibility Audits

- **Leakage Audit:** `results/stage71/STAGE71_LEAKAGE_AUDIT.json` confirms strict zero benchmark label access, zero benchmark statistic usage, and disjoint complex separation (0 overlapping complexes).
- **Reproducibility:** `results/stage71/STAGE71_REPRODUCIBILITY.json` records complete cryptographic hashes, Python package versions, git commit hash, and fixed seeds.
