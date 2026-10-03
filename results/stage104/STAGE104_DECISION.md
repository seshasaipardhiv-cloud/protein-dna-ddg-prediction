# STAGE 104 — HONEST EVALUATION INFRASTRUCTURE REPORT
**Zero-Shot Generalization & Non-Homologous Holdout Audit**

## Executive Summary
Stage 104 constructed an uncontaminated, non-homologous evaluation ecosystem strictly isolated from the 93 benchmark complexes and from sequence homology at the 30% sequence identity threshold. Across 6 unified non-benchmark literature sources (DEV_CURATED, STAGE84_POOL, PDA_MUTPRED_2026, PNBACE_PROTEIN, SAMPDI_3Dv2_PROTEIN, PEMPNI), 267 complexes (1,174 mutations) were purged due to exact benchmark overlap or ≥ 30% sequence identity homology. The remaining 914 clean mutations across 167 complexes in 112 clusters were split by cluster size into Training Pool $T$ (88 clusters, 661 mutations) and Locked Holdout $H$ (24 clusters, 253 mutations, SHA-256: `0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975`).

Holdout $H$ was scored strictly ONCE under governance firewall rules (Access Count: 1 of 3).

---

## 1. Honest Baseline Numbers Table
| Model | Cohort | N Mutations | SSE | SST | $R^2$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Portable Stage98 (Grouped CV by `cluster_30`)** | Training Pool T (OOF) | 661 | 444.7540 | 385.9788 | **-0.152276** | 0.5039 | 0.8203 |
| **Portable Stage98 (Two-Tower Operators)** | Locked Holdout H | 253 | 185.4522 | 158.3790 | **-0.170940** | 0.5682 | 0.8562 |
| **Trivial Baseline 1: Global Mean ($T$ Mean)** | Locked Holdout H | 253 | 165.4779 | 158.3790 | **-0.044823** | 0.5347 | 0.8087 |
| **Trivial Baseline 2: Per-Source Mean** | Locked Holdout H | 253 | 176.2433 | 158.3790 | **-0.112795** | 0.5204 | 0.8346 |
| **Trivial Baseline 3: Ridge (Simple Physico-chemical)** | Locked Holdout H | 253 | 162.6507 | 158.3790 | **-0.026972** | 0.5294 | 0.8018 |
| **Trivial Baseline 4: LightGBM (Simple Physico-chemical)** | Locked Holdout H | 253 | 165.0250 | 158.3790 | **-0.041963** | 0.5399 | 0.8076 |

---

## 2. Variance Decomposition (Between-Complex vs Within-Complex Share)
| Cohort | N Mutations | N Complexes | Total SST | Between-Complex SSB | Between-Complex Share (%) | Within-Complex SSW | Within-Complex Share (%) | Oracle Complex-Mean $R^2$ Upper Bound |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Training Pool T** | 661 | 126 | 385.9788 | 238.4720 | **61.78%** | 147.5069 | **38.22%** | **0.617837** |
| **Locked Holdout H** | 253 | 41 | 158.3790 | 38.1706 | **24.10%** | 120.2084 | **75.90%** | **0.241008** |

---

## 3. Label-Noise Ceiling Audit
- **Replicate Mutations Identified:** 1,916 / 2,088 across literature sources (91.8%).
- **Mean Replicate Standard Deviation:** **0.6565 kcal/mol**
- **Median Replicate Standard Deviation:** **0.3200 kcal/mol**
- **Inter-Laboratory Replicate Noise Variance:** $\sigma^2_{\text{noise}} = 1.2067\text{ (kcal/mol)}^2$
- **Total Variance in $T$:** $\text{Var}(y_T) = 0.5848\text{ (kcal/mol)}^2$
- **Total Variance in $H$:** $\text{Var}(y_H) = 0.6285\text{ (kcal/mol)}^2$
- **Significance:** Because experimental noise across independent laboratories exceeds the variance of the true $\Delta\Delta G$ signal, uncalibrated zero-shot prediction naturally hits a negative $R^2$ ceiling unless complex-specific baseline offsets can be established.

---

## 4. Portability Audit Summary
- **Legacy Components Dropped:** The historical 40-stage residual cascade (`y_stage76`, `y_stage97`, `residual_s76`, `residual_s97`) was dropped because it relied on pre-saved arrays existing only for dev (1,180) and benchmark (976).
- **Portable Architecture Retained:** All 43 biophysical operator transition channels (TW hydration entropy, TD DNA indirect readout, TE electrostatics, TA allostery, and cross-terms) and 35 context features were verified 100% computable from (PDB structure + mutation) alone.
- **Portability Test:** Validated on 5 completely new complexes from $T$ with zero NaNs and 0.19s extraction latency.

---

## 5. Official Scientific Decision & Conclusion
> DECISION CONCLUSION: The true zero-shot R² of the Stage98 approach on non-homologous data (< 30% sequence identity) is NOT close to 0.30, but SUBSTANTIALLY LOWER: R² = -0.1709 on Locked Holdout H (and R² = -0.1523 under grouped CV on Training Pool T), performing worse than the trivial global mean (R² = -0.0448) and simple physico-chemical Ridge regression (R² = -0.0270). Variance decomposition reveals that 61.78% of Training Pool T's SST and 24.10% of Holdout H's SST is between-complex variance (with oracle complex-mean R² bounds of 0.6178 and 0.2410 respectively), demonstrating that uncalibrated complex-level experimental offsets dominate prediction error across non-homologous targets. The historical benchmark R² ≈ 0.30 was driven by sequence homology leakage (where 267 of 434 literature complexes shared ≥ 30% identity with the benchmark) combined with cumulative residual tuning over 21 benchmark accesses, rather than genuine generalizable biophysical signal.

---

## 6. Governance & Firewall Compliance
- **Official Benchmark:** NEVER RUN (`99_final_benchmark.py` was NOT executed). Benchmark label access count strictly preserved at **21**.
- **Holdout H Budget:** 1 of 3 permitted evaluations executed and logged.
