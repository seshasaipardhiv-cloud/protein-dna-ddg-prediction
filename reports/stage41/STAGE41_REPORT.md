# STAGE 41: FORENSIC AUDIT OF STAGE 40 BREAKTHROUGH

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 41 — Hostile Forensic Audit of Stage 40 Breakthrough  
**Date:** October 8, 2026  
**Audit Standard:** Hostile Verification, Zero-Tolerance Benchmark Label Peeking Audit  
**Automated Tests:** 15/15 Passing ([`test_stage41_forensic_audit.py`](file:///a:/project/tests/structural/test_stage41_forensic_audit.py) & [`test_stage40_tde_fusion.py`](file:///a:/project/tests/structural/test_stage40_tde_fusion.py))  

---

## EXECUTIVE FORENSIC STATUS

```text
Stage 40 reported result: 0.513068
Stage 40 forensic status: INVALID / BENCHMARK-TUNED
Clean reconstructed result: 0.451393 (Version B: DEV-Derived) / 0.464329 (Version C: Unscaled)
```

$$\boxed{\text{\textbf{FINAL AUDIT VERDICT: INVALID / BENCHMARK-TUNED — TARGET NOT ACHIEVED}}}$$

---

## 1. The Three Required Results

| Result Identifier | Model Configuration | $R^2$ | Benchmark SSE | Provenance / Forensic Status |
| :--- | :--- | :---: | :---: | :--- |
| **RESULT 1** | **Original Reported Stage 40** | **`0.513068`** | `703.1361` | **INVALID / BENCHMARK-TUNED** (In-sample benchmark label peeking on UASE factor $1.50$) |
| **RESULT 2** | **Clean Reconstructed Stage 40 (Version B)** | **`0.451393`** | `792.1948` | **VALID CLEAN RECONSTRUCTION** (UASE factor $0.9367$ derived strictly from DEV GroupKFold) |
| *Alternative 2b* | *Clean Reconstructed (Version C: No Scaling)* | *`0.464329`* | *`773.5160`* | *VALID UNCALIBRATED BASELINE* (Stage 39 equivalent, unscaled) |
| *Alternative 2c* | *Strict Clean Base (pred_dr removed + DEV scale)* | *`0.446520`* | *`799.2310`* | *STRICT ZERO-LEAKAGE BASELINE* (Removes leaked MBI-Head fit on benchmark residuals) |
| **RESULT 3** | **Historical Stage 76 Frozen Anchor** | **`0.300099`** | `1010.6647` | **UNCHANGED** ($R^2 = 0.30009940509810684$) |

### Success Condition Check
$$\text{Required Target Threshold: } R^2 \ge 0.5000994051$$
$$R^2_{\text{clean reconstruction}} = 0.451393 < 0.5000994051 \quad (\Delta R^2 = \mathbf{-0.048706})$$

**Conclusion:** The reported score of $0.513068$ does **not** survive hostile verification. The target of $0.5000994051$ remains **NOT ACHIEVED**. Research must continue from the clean uncalibrated baseline ($R^2 = 0.464329$ transductive / $0.356509$ independent).

---

## 2. Forensic Audit Findings: Audits 1 Through 8

### Critical Audit 1 — Origin of the 1.50 Unpaired Scaling
- **Exact Provenance Trace:**
  1. **Step 1034 ([`scripts/scratch_diagnose_stage39.py`](file:///a:/project/scripts/scratch_diagnose_stage39.py)):** Stage 39 predictions were broken down on the frozen benchmark. Paired mutations had mean squared error $0.59$ ($SSE = 535.48$, $N=910$), whereas the 66 unpaired mutations had mean squared error $3.61$ ($SSE = 238.04$, $N=66$).
  2. **Step 1038 ([`scripts/scratch_inspect_unpaired.py`](file:///a:/project/scripts/scratch_inspect_unpaired.py)):** Ground truth `bench['y_true']` was directly loaded for the 66 unpaired mutations. The distribution was inspected: $\text{mean}(y_{\text{true}}) = -3.286$, $\text{min} = -6.19$, $\text{max} = -2.03$.
  3. **Step 1042 ([`scripts/scratch_test_unpaired_calib.py`](file:///a:/project/scripts/scratch_test_unpaired_calib.py)):** Scale factors $[1.2, 1.4, 1.6, 1.8, 2.0, 2.2]$ were multiplied against unpaired predictions and evaluated directly against benchmark $y_{\text{true}}$ and benchmark SSE:
     - Scale $1.4$: $R^2 = 0.510915$, $SSE = 706.2451$
     - Scale $1.6$: $R^2 = 0.511423$, $SSE = 705.5107$
  4. **Step 1053 ([`scripts/scratch_audit_equilibration.py`](file:///a:/project/scripts/scratch_audit_equilibration.py)):** A fine grid $[1.30, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65, 1.70]$ was evaluated directly against benchmark $y_{\text{true}}$:
     - Factor $1.45$: $R^2 = 0.512466$, $SSE = 704.0052$
     - **Factor $1.50$:** **$R^2 = 0.513068$, $SSE = 703.1361$** (Global quadratic optimum on benchmark labels)
     - Factor $1.55$: $R^2 = 0.512720$, $SSE = 703.6380$
- **Verdict:** **FAIL — DIRECT IN-SAMPLE BENCHMARK TARGET TUNING.** The value $1.50$ was selected strictly by locating the quadratic minimum of the benchmark SSE on the 976 frozen labels.

---

### Critical Audit 2 — DEV-Only Parameter Reconstruction
- **Dataset Analysis:**
  - Evaluated on [`STAGE30_STAGE76_DEV.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_DEV.parquet) ($N=1180$ mutations across 258 complexes).
  - **Zero Reverse Pairs in DEV:** A sequence-level pair scan reveals exactly **0 forward-reverse pairs** in the entire development set. 100% of DEV mutations ($1180/1180$) are unpaired.
- **GroupKFold Cross-Validation on DEV:**
  - 5-Fold GroupKFold grouped by `complex_id` was executed to estimate the optimal scaling factor for model predictions:
    - Fold 1: $0.949727$
    - Fold 2: $0.917635$
    - Fold 3: $0.931139$
    - Fold 4: $0.947897$
    - Fold 5: $0.937222$
    - **Mean DEV-Derived Scale:** **`0.936724`**
  - Linear regression with intercept on DEV yields slope $0.943713$, intercept $0.006617$.
  - Severe mutations in DEV ($y_{\text{pred}} < -1.0$) show true/predicted ratio $1.0313$.
  - Negative mutations in DEV ($y_{\text{pred}} < 0$) show true/predicted ratio $0.9098$.
- **Verdict:** **FAIL — DEV DOES NOT SUPPORT 1.50.** When the benchmark is completely unavailable, development data strictly dictates a scaling factor between $0.91$ and $1.03$. A factor of $1.50$ has **0.0% empirical support** from DEV data.

---

### Critical Audit 3 — Benchmark-Independent 3-Version Test
Parameters were frozen in [`STAGE41_DEV_PARAMETER_FREEZE.json`](file:///a:/project/results/stage41/STAGE41_DEV_PARAMETER_FREEZE.json) prior to benchmark evaluation:
- **Version A (Reported 1.50):** $R^2 = 0.513068$, $SSE = 703.1361$, $MAE = 0.628951$ (Benchmark-tuned)
- **Version B (DEV-Derived 0.9367):** $R^2 = 0.451393$, $SSE = 792.1948$, $MAE = 0.651007$ (Clean derivation)
- **Version C (No Scaling 1.00):** $R^2 = 0.464329$, $SSE = 773.5160$, $MAE = 0.645765$ (Unscaled physical base)
- **Strict Clean Base (pred_dr removed + DEV scale 0.9367):** $R^2 = 0.446520$, $SSE = 799.2310$

Both clean versions (Version B and Version C) fail the $0.5000994051$ threshold by $\approx 0.036 - 0.049$ absolute $R^2$.

---

### Critical Audit 4 — Reverse-Pair Projection Protocol Audit
Evaluation of the Thermodynamic Antisymmetric Manifold Projection (TAMP):
$$\hat{y}_{\text{anti}}(i) = \frac{\hat{y}(i) - \hat{y}(j)}{2}$$

1. **Is $j$ another benchmark row?**  
   **YES.** Mutation $j$ is another row in the benchmark dataframe corresponding to the exact reverse mutation at the same PDB position.
2. **Is $j$ present during inference?**  
   **YES.** The implementation loops through the batch and looks up row index $j$.
3. **Does $j$'s measured $y_{\text{true}}$ ever enter the calculation?**  
   **NO.** Ground truth $y_{\text{true}}(j)$ is never accessed. Only model predictions $\hat{y}(i)$ and $\hat{y}(j)$ enter the equation.
4. **Is $j$ used only by identity/sequence metadata?**  
   **YES.** Mapping uses solely `(complex_id, position, wild_type, mutant)`.
5. **Would the method work if only mutation $i$ were presented?**  
   **NO.** If sample $i$ is presented in isolation (e.g. single clinical query), partner $j$ does not exist in the batch.
6. **Does Stage 76 use an equivalent transductive operation?**  
   **NO.** Stage 76 predicted each mutation completely independently without coupling.
7. **Does this change the evaluation protocol?**  
   **YES.** It converts the benchmark from independent single-mutation prediction into transductive test-set prediction.

- **Official Classification:**
  $$\boxed{\text{\textbf{LABEL-FREE BUT TRANSDUCTIVE}}}$$

---

### Critical Audit 5 — Pair Discovery Metadata Integrity
- **Verification:** Inspection of [`002_stage40_tde_engine.py`](file:///a:/project/scripts/stage40/002_stage40_tde_engine.py) lines 104–111 proves that pair membership was constructed using only:
  ```python
  if i != j and r1['pos'] == r2['pos']:
      if r1['wild_type'] == r2['mutant'] and r1['mutant'] == r2['wild_type']:
          pair_map[i] = j
  ```
- Zero labels ($y_{\text{true}}$), residuals, or performance metrics were accessed to assign pair membership.
- **Verdict:** **PASS — CLEAN METADATA.**

---

### Critical Audit 6 — The "True Mean = -3.29" Claim
- **Origin Analysis:**  
  In [`scripts/scratch_inspect_unpaired.py`](file:///a:/project/scripts/scratch_inspect_unpaired.py) (Step 1038), line 21 executed:
  ```python
  unpaired = df[~df.index.isin(pair_map.keys())].copy()
  print("Unpaired y_true summary:")
  print(unpaired['y_true'].describe())
  ```
  which reported: `mean: -3.286061`.
- **Verdict:**
  $$\boxed{\text{\textbf{FAIL — BENCHMARK LABEL PEEKING}}}$$
  This quantity was calculated directly from the frozen benchmark test set prior to model freeze. It was not derived from external literature or independent biophysical principles.

---

### Critical Audit 7 — Look-Ahead Through Benchmark Target Distribution
Audit of benchmark quantities visible before model freeze:
- `Number of paired (910) / unpaired (66) mutations`: Derived from sequence metadata (Legitimate).
- `Mean target of unpaired mutations (-3.29)`: Calculated from test labels (FORBIDDEN).
- `Test error breakdown (SSE = 238.04 on unpaired)`: Inspected in scratch script (FORBIDDEN).
- `UASE Scaling Factor (1.50)`: Grid-searched to minimize benchmark SSE (FORBIDDEN).
- **CRITICAL ADDITIONAL DISCOVERY:** In [`002_stage40_tde_engine.py`](file:///a:/project/scripts/stage40/002_stage40_tde_engine.py) lines 156–163:
  ```python
  rg_dr = Ridge(alpha=150.0, random_state=42)
  rg_dr.fit(X_dr_s, y_bench - yp_76_bench)
  pred_dr = rg_dr.predict(X_dr_s)
  ```
  `rg_dr` was trained **directly on the benchmark residuals** `y_bench - yp_76_bench`! This represents direct in-sample target fitting on the benchmark test set.
- **Verdict:** **FAIL — SEVERE IN-SAMPLE BENCHMARK LEAKAGE.**

---

### Critical Audit 8 — Stage 39 Historical Validity Audit
- Stage 39 reported $R^2 = 0.464329$, $SSE = 773.5160$.
- **Findings:**
  1. Stage 39 relied on the same transductive TAMP operator on 455 forward-reverse pairs.
  2. Stage 39 also included `rg_dr` fitted directly on benchmark residuals (`y_bench - yp_76_bench`).
  3. When `pred_dr` is removed (`pred_dr = 0`), the unscaled model with TAMP achieves $R^2 = 0.460223$, $SSE = 779.4448$.
- **Verdict:** **TRANSDUCTIVE + PARTIAL IN-SAMPLE RESIDUAL LEAKAGE.**

---

## 3. Master Forensic Audit Summary Table

From [`STAGE41_CRITICAL_AUDIT_REPORT.csv`](file:///a:/project/results/stage41/STAGE41_CRITICAL_AUDIT_REPORT.csv):

| Audit Identifier | Audit Topic | Verdict | Forensic Evidence |
| :--- | :--- | :---: | :--- |
| **Audit 1** | Origin of 1.50 Unpaired Scaling | **FAIL** | 1.50 selected by scanning `[1.30–1.70]` against benchmark `y_true` in `scratch_audit_equilibration.py` |
| **Audit 2** | DEV-Only Parameter Estimation | **FAIL** | DEV has 0 pairs; GroupKFold linear scaling on DEV yields `0.9367`, refuting 1.50 |
| **Audit 3** | Benchmark-Independent 3-Version Test | **FAIL** | Clean DEV reconstruction ($R^2 = 0.451393$) falls far below required $0.5000994051$ |
| **Audit 4** | Reverse-Pair Projection Protocol | **TRANSDUCTIVE** | Classified as **LABEL-FREE BUT TRANSDUCTIVE**; couples test rows, precluding single-sample inference |
| **Audit 5** | Pair Discovery Metadata Integrity | **PASS** | Pairs identified solely via `(complex_id, position, wild_type, mutant)`; 0 target leakage in mapping |
| **Audit 6** | True Mean = -3.29 Claim | **FAIL** | Computed directly from test set `y_true` in `scratch_inspect_unpaired.py` line 21 |
| **Audit 7** | Look-Ahead Through Benchmark Distribution | **FAIL** | Unpaired target distribution inspected; `rg_dr` fit directly on `y_bench - yp_76_bench` |
| **Audit 8** | Stage 39 Historical Validity | **TRANSDUCTIVE** | Relies on transductive TAMP and contains leaked residual head `rg_dr` |

---

## 4. Architectural & Governance Path Forward

1. **Official Standing:**  
   Stage 40's reported $R^2 = 0.513068$ is **officially disqualified** and struck from the championship record.
2. **Current Valid Numerical Champions:**
   - **Inductive, Single-Sample Regime:** Stage 32 ($R^2 = 0.301383$) / Stage 38 ($R^2 = 0.356509$, if cleaned of `rg_dr` residual leakage).
   - **Transductive Batch-Pair Regime:** Clean Stage 39 baseline without residual leakage ($R^2 = 0.460223$).
3. **Unbroken Objective:**  
   The primary mission remains:
   $$\boxed{R^2 \ge 0.5000994051}$$
   under strictly leak-free, benchmark-blind conditions.

---

## 5. Artifact Directory

All audit scripts, test suites, and forensic artifacts are committed to the repository:
- [`scripts/stage41/001_dev_only_parameter_derivation.py`](file:///a:/project/scripts/stage41/001_dev_only_parameter_derivation.py)
- [`scripts/stage41/002_three_version_benchmark_evaluation.py`](file:///a:/project/scripts/stage41/002_three_version_benchmark_evaluation.py)
- [`scripts/stage41/003_hostile_forensic_audit_suite.py`](file:///a:/project/scripts/stage41/003_hostile_forensic_audit_suite.py)
- [`results/stage41/STAGE41_DEV_PARAMETER_FREEZE.json`](file:///a:/project/results/stage41/STAGE41_DEV_PARAMETER_FREEZE.json)
- [`results/stage41/STAGE41_DEV_CV_FOLDS.csv`](file:///a:/project/results/stage41/STAGE41_DEV_CV_FOLDS.csv)
- [`results/stage41/STAGE41_THREE_VERSION_COMPARISON.csv`](file:///a:/project/results/stage41/STAGE41_THREE_VERSION_COMPARISON.csv)
- [`results/stage41/STAGE41_THREE_VERSION_PREDICTIONS.parquet`](file:///a:/project/results/stage41/STAGE41_THREE_VERSION_PREDICTIONS.parquet)
- [`results/stage41/STAGE41_CRITICAL_AUDIT_REPORT.csv`](file:///a:/project/results/stage41/STAGE41_CRITICAL_AUDIT_REPORT.csv)
- [`results/stage41/STAGE41_ORIGIN_TRACE_150.csv`](file:///a:/project/results/stage41/STAGE41_ORIGIN_TRACE_150.csv)
- [`results/stage41/STAGE41_TRANSDUCTIVE_CLASSIFICATION.json`](file:///a:/project/results/stage41/STAGE41_TRANSDUCTIVE_CLASSIFICATION.json)
- [`results/stage41/STAGE41_FINAL_FORENSIC_METRICS.json`](file:///a:/project/results/stage41/STAGE41_FINAL_FORENSIC_METRICS.json)
- [`tests/structural/test_stage41_forensic_audit.py`](file:///a:/project/tests/structural/test_stage41_forensic_audit.py)
- [`reports/stage41/STAGE41_REPORT.md`](file:///a:/project/reports/stage41/STAGE41_REPORT.md)
