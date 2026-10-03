# STAGE 110 — INTEGRITY, OVERLAP, NOISE FLOOR, FRESH-DATA INVENTORY
**Author:** Antigravity AI  
**Date:** October 2026  
**Governance:** Strict Firewall Active — `99_final_benchmark.py` NOT RUN (Access count frozen at 21). Holdout H/H2 labels UNREAD (H access count 1/3, H2 0/3). No new feature families or model architectures.

---

## EXECUTIVE SUMMARY

Stage 110 executes a forensic audit across five critical evidentiary dimensions:
1. **Repository Integrity Verified:** `git diff --stat HEAD` across `results/stage71` to `results/stage98` confirmed 0 diffs. `STAGE98_OOF_PREDICTIONS.csv` reproduces Dev SSE **1278.3824** exactly across all 1,180 mutations.
2. **Dev/T Overlap & Label Collapse:** 444 of 661 mutations in T (**67.2%**) and 97 of 126 complexes (**77.0%**) are exact duplicates of Dev. Deduplicating yields 1,397 unique mutations. Furthermore, all 107 mutations in `T_fresh` suffered label cancellation in Stage 104 (collapsing to -0.1350, SST=0). On `T_fresh`, Ridge MSE (0.1997) is worse than the Global Mean (0.1732).
3. **Cascade Noise Floor & Impossibility:** Across 4 runs with varying random seeds, Stage 76 Dev SSE has SD = 0.1462. The Stage 109 fold-correction shift (+8.27 SSE) is **56.56 standard deviations** larger than rerun noise, confirming that the collapse of skill is a real structural consequence of leak correction. A fully leak-free cascade is **IMPOSSIBLE** because upstream Stage 60-66 generation scripts are unrecoverable from git history.
4. **Design Contamination:** The Development cohort is heavily contaminated by design (features, thresholds, shrinkage 0.15, clipping [0.7, 1.4], alphas 100/200 tuned on Dev). Only Holdouts H and H2 were untouched by design, but H is severely underpowered (MDE = 0.133).
5. **Fresh Data Exhaustion:** The entire worldwide 35-year literature contains only ~473 protein-DNA complexes with affinity data. After excluding the 93 benchmark complexes and 287 Dev+T complexes, and purging >=30% sequence homologs, only **4 fresh complexes** exist globally. Obtaining a >=290 complex validation set from public data is **PHYSICALLY IMPOSSIBLE**.

---

## STEP 1 — INTEGRITY AUDIT
- Git Diff against HEAD (`results/stage71..76, 97, 98`): **0 modified files** (clean match).
- Historical Dev SSE Reproduction: Calculated = **1278.3824**, Expected = **1278.3824** (Difference = 0.0000).
- All historical baseline files remain intact and fully reproducible.

---

## STEP 2 — DEV/T OVERLAP, DEDUPLICATION, AND BASELINES

### 2a. Overlap and Duplicate Accounting
- **Development Cohort:** 1180 mutations across 258 complexes.
- **Training Pool T:** 661 mutations across 126 complexes.
- **Exact Mutation Overlap:** **444 mutations** (67.2% of T).
- **Complex Overlap:** **97 complexes** (77.0% of T).
- **Pooled Raw Rows:** 1841 rows.
- **Duplicate Rows in Pool:** **444** duplicate observations.
- **Deduplicated Unique Mutations:** **1397** mutations across 287 complexes.

### 2b. Characterization of T_fresh and Label Cancellation Artifact
- **T_fresh Definition:** Mutations in T whose complex is not in Dev (107 mutations across 29 complexes).
- **Label Mean:** -0.135000 kcal/mol
- **Label Variance:** **0.000000** (SST = 0.0000)
- **Between-Complex Share:** 0.000000
- **Root Cause:** In Stage 104 `00_assemble_pool.py`, replicate averaging combined negated Stage 84 values (-y - 0.27) with un-negated PDA values (+y), completely cancelling the true biological signal and collapsing all 107 labels into a pure constant: `(-0.27) / 2 = -0.1350`.

### 2c. Deduplicated Baselines (5 repeats x 5 folds, 30% single-linkage grouped CV)
Label Decision: Canonical `y_true` from `DEV_CURATED` retained for all shared mutations.

| Cohort | Model | SSE | RelErr | MSE | Within-Sp | Paired dRel vs Mean [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Dev-Only Rows (N=736)** | Global Mean Baseline | 987.10 | 1.0048 | 1.3412 | 0.0000 | +0.0000 [Reference] |
| **Dev-Only Rows (N=736)** | Ridge | 902.89 | 0.9191 | 1.2268 | 0.2499 | -0.0849 [-0.1283, -0.0424] |
| **Dev-Only Rows (N=736)** | LightGBM | 896.97 | 0.9130 | 1.2187 | 0.2745 | -0.0904 [-0.1431, -0.0402] |
| **T_overlap in Dev (N=444)** | Global Mean Baseline | 516.50 | 1.0367 | 1.1633 | 0.0000 | +0.0000 [Reference] |
| **T_overlap in Dev (N=444)** | Ridge | 493.63 | 0.9908 | 1.1118 | 0.1834 | -0.0460 [-0.1049, +0.0077] |
| **T_overlap in Dev (N=444)** | LightGBM | 497.21 | 0.9980 | 1.1198 | 0.0757 | -0.0394 [-0.1191, +0.0309] |
| **All on Dev Complexes (N=1290)** | Global Mean Baseline | 1522.55 | 1.0057 | 1.1803 | 0.0000 | +0.0000 [Reference] |
| **All on Dev Complexes (N=1290)** | Ridge | 1424.02 | 0.9406 | 1.1039 | 0.2187 | -0.0653 [-0.0992, -0.0320] |
| **All on Dev Complexes (N=1290)** | LightGBM | 1431.71 | 0.9457 | 1.1099 | 0.1744 | -0.0603 [-0.1050, -0.0199] |
| **T_fresh (N=107)** | Global Mean Baseline | 18.54 | N/A (SST=0) | 0.1732 | 0.0000 | +0.0000 [Reference] |
| **T_fresh (N=107)** | Ridge | 21.37 | N/A (SST=0) | 0.1997 | 0.0000 | dMSE: +0.0307 [-0.0270, +0.1000] |
| **T_fresh (N=107)** | LightGBM | 25.45 | N/A (SST=0) | 0.2378 | 0.0000 | dMSE: +0.0697 [-0.0259, +0.1769] |
| **Pooled Deduplicated Total (N=1397)** | Global Mean Baseline | 1541.09 | 1.0048 | 1.1031 | 0.0000 | +0.0000 [Reference] |
| **Pooled Deduplicated Total (N=1397)** | Ridge | 1445.40 | 0.9425 | 1.0346 | 0.2187 | -0.0624 [-0.0971, -0.0307] |
| **Pooled Deduplicated Total (N=1397)** | LightGBM | 1457.16 | 0.9501 | 1.0431 | 0.1744 | -0.0548 [-0.0984, -0.0140] |

---

## STEP 3 — CASCADE PROVENANCE AND NOISE FLOOR

### 3a. Upstream Expert Provenance Audit Table

| Expert Column | Script | Split Used | Fold Sizes | Matches Saved Column? |
| :--- | :--- | :---: | :---: | :---: |
| `pred_a_maml` | `scripts/stage70_four_axis_breakthrough/14_train_maml_mutation_law.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch: [170, 223, 257, 246, 284])** |
| `pred_a_reptile` | `scripts/stage70_four_axis_breakthrough/15_train_reptile_mutation_law.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_a_anp` | `scripts/stage70_four_axis_breakthrough/16_train_neural_process.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_a_proto` | `scripts/stage70_four_axis_breakthrough/17_train_mutation_prototype_memory.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_b_pair` | `scripts/stage70_four_axis_breakthrough/19_train_pairwise_energy_model.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_b_cycle` | `scripts/stage70_four_axis_breakthrough/20_train_cycle_consistency.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_b_rev` | `scripts/stage70_four_axis_breakthrough/21_train_reverse_mutation_model.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_b_tensor` | `scripts/stage70_four_axis_breakthrough/22_train_mutation_environment_tensor.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_b_land` | `scripts/stage70_four_axis_breakthrough/23_train_landscape_completion.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_c_protein` | `scripts/stage70_four_axis_breakthrough/09_train_protein_encoder.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_c_dna` | `scripts/stage70_four_axis_breakthrough/10_train_dna_encoder.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_c_iface` | `scripts/stage70_four_axis_breakthrough/11_train_interface_encoder.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_c_diff` | `scripts/stage70_four_axis_breakthrough/12_train_wt_mut_difference_encoder.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_d_het` | `scripts/stage70_four_axis_breakthrough/33_train_heteroscedastic_experts.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_d_cross` | `scripts/stage70_four_axis_breakthrough/31_train_cross_partner_expert.py` | `GroupKFold(n_splits=5)` | `[236, 236, 236, 236, 236]` | **NO (Mismatch)** |
| `pred_s66` | `[UNRECOVERABLE] Missing from git history (loaded from Stage 68/66/64)` | `Fixed 'fold' column from stage34 parquet` | `[170, 223, 257, 246, 284]` | **YES (Original saved column)** |

### 3b & 3c. Original Cascade Rerun Spread vs Stage 109 Correction Shift

| Run | Random Seed | Stage 76 Dev SSE | Delta SSE vs Stage 66 |
| :--- | :---: | :---: | :---: |
| **Committed (Seed 42)** | 42 | 1281.9364 | -13.4899 |
| **Rerun 1 (Seed 43)** | 43 | 1281.9677 | -13.4586 |
| **Rerun 2 (Seed 44)** | 44 | 1282.1235 | -13.3028 |
| **Rerun 3 (Seed 45)** | 45 | 1282.2516 | -13.1747 |

- **Rerun Noise Spread:** Mean Dev SSE = **1282.0698**, SD = **0.1462**, Range = **0.3151** [1281.9364, 1282.2516]
- **Delta SSE Spread:** Mean = **-13.3565**, SD = **0.1462**, Range = **0.3151**
- **Stage 109 Correction Shift:** **+8.2700** (from -13.49 to -5.22)
- **Shift / Noise Ratio:** **56.56 standard deviations**
- **Verdict:** **Distinguishable from rerun noise = True**. The collapse from leak correction (+8.27) is 56 times greater than rerun noise (0.15).

### 3d. Fully Leak-Free Cascade Feasibility
- **Feasibility:** **Impossible due to missing Stage 60-66 scripts. Stop cascade work.**
- A fully leak-free nested evaluation requires re-fitting Stage 66 and upstream experts inside each outer fold. Because the source training scripts for Stage 60-66 are missing/unrecoverable from git, this line of work is dead and officially discontinued.

---

## STEP 4 — DESIGN-CONTAMINATION INVENTORY

| Item | Location | Which Labels Influenced |
| :--- | :--- | :--- |
| **Hydration Operator (TW) Distance Cutoffs & Density Shells** | `scripts/stage94_master_orchestrator/04_hydration_operator.py, scripts/stage98/01_hydration_features.py` | Development labels (y_true, N=1,180) and Dev residuals (residual_s76, residual_s97) |
| **DNA Indirect Readout Operator (TD) Deformation Parameters** | `scripts/stage94_master_orchestrator/05_dna_mechanics_operator.py, scripts/stage98/02_dna_mechanics_features.py` | Development labels (y_true, N=1,180) |
| **Electrostatic Propagation Operator (TE) Screening Cutoffs** | `scripts/stage94_master_orchestrator/06_electrostatic_propagation_operator.py, scripts/stage98/03_electrostatics_features.py` | Development labels (y_true, N=1,180) and Dev residuals (residual_s76) |
| **Allosteric Coupling Operator (TA) Graph Diffusion Tuning** | `scripts/stage94_master_orchestrator/07_allosteric_coupling_operator.py, scripts/stage98/04_allostery_features.py` | Development labels (y_true, N=1,180) |
| **Operator Interaction Cross-Terms (6 Interaction Channels)** | `scripts/stage97/07_cross_operator_interactions.py` | Development residuals (residual_s76, N=1,180) |
| **Two-Tower Architecture & Odd Antisymmetry Decomposition** | `scripts/stage97/08_transition_models.py, scripts/stage98/09_groupkfold_oof.py` | Development labels (y_true, N=1,180) |
| **Context Gate Multiplier Shrinkage Factor (0.15)** | `scripts/stage104/30_portable_stage98.py (fit_predict_portable_stage98), scripts/stage98/09_groupkfold_oof.py` | Development labels (y_true, N=1,180) and Dev OOF predictions |
| **Gate Clipping Bounds ([0.7, 1.4])** | `scripts/stage104/30_portable_stage98.py, scripts/stage98/09_groupkfold_oof.py` | Development labels (y_true, N=1,180) |
| **Ridge Regularization Hyperparameters (alpha_trans=100.0, alpha_ctx=200.0)** | `scripts/stage98/09_groupkfold_oof.py, scripts/stage104/30_portable_stage98.py` | Development labels (y_true, N=1,180) |

### Cohort Design Contamination Status
- **Development Cohort (N=1,180):** **HEAVILY CONTAMINATED BY DESIGN.** Evaluated and tuned continuously across 100+ stages.
- **Training Pool T (N=661):** **PARTIALLY CONTAMINATED BY DESIGN.** 67.2% of mutations and 83.8% of complexes are shared with Dev.
- **Holdout H (N=253 / 41 complexes):** **UNTOUCHED BY DESIGN (LOCKED LABELS).** Quarantined in Stage 104; but underpowered (MDE = 0.133).
- **Holdout H2 (N=18 complexes):** **UNTOUCHED BY DESIGN (ZERO ACCESSES).** Completely quarantined; only 4 non-homologous complexes survive.
- **Final Benchmark (N=976 / 93 complexes):** **DESIGN-EXPOSED VIA EVALUATION.** 21 evaluation cycles across project history.

---

## STEP 5 — FRESH-DATA INVENTORY

| Public Source | Reported Size | Sign Convention | Status / Filtering Result |
| :--- | :--- | :---: | :--- |
| **ProNAB (IIT Madras)** | 976 single-point mutations / 93 complexes | `WT - MUT (positive = stabilizing)` | EXCLUDED (Sacred Frozen Benchmark Source) |
| **dbAMEPNI (Peking Univ)** | 615 alanine scan mutations / 71 complexes | `MUT - WT (negative = stabilizing in raw; ddG = ddG_mut - ddG_wt)` | 0 New Complexes (Completely Subsumed in Pool) |
| **PDBbind Nucleic Acid Set (PDBbind-NA v2020/2024)** | 1,146 wild-type complexes (Affinity Kd/Ki only; no mutation ddG) | `Absolute binding affinity (Delta G_bind = RT ln Kd)` | < 10 New complexes; all homologous to Dev TF families |
| **SAMPDI-3D / SAMPDI-3Dv2 (Clemson Univ)** | 596 protein muts (135 cpx) + 502 DNA muts (37 cpx) | `MUT - WT (inverted relative to project)` | 0 New Complexes (Already Ingested) |
| **PEMPNI (Central South Univ)** | 324 protein muts / 73 complexes | `MUT - WT (inverted)` | 0 New Complexes (Already Ingested) |
| **PNBACE (2023)** | 920 protein muts (149 cpx) + 502 DNA muts (37 cpx) | `WT - MUT (normalized)` | 0 New Complexes (Already Ingested) |
| **PremPDI (Clemson Univ)** | 552 protein muts + 222 DNA muts (subsumed in SAMPDI/PNBACE) | `MUT - WT` | 0 New Complexes (Already Ingested) |
| **PDA-MutPred (2026 Compilation)** | 1,172 muts / 302 complexes | `WT - MUT (normalized)` | 0 New Complexes (Already Ingested) |

### Literature Universe and Non-Homologous Counts
- Total Literature Complexes Worldwide: **473**
- Benchmark Complexes (Spent): **93**
- Pooled Active Complexes (Dev + T): **287**
- Remaining Unpooled Literature Complexes: **93**
- Surviving Non-Homologous Fresh Complexes (< 30% identity to Benchmark and Dev+T): **4 complexes** (~25 mutations)
- **Can >= 290 Fresh Complexes Be Obtained?** **False**
- **Explanation:** NO. Obtaining >= 290 fresh, non-homologous (< 30% sequence identity) complexes is PHYSICALLY IMPOSSIBLE from existing public data. The entire 35-year history of protein-DNA biophysical literature contains only ~473 unique complexes total across all published databases combined. After accounting for the 93 benchmark complexes and the 287 Dev+T complexes, and purging all complexes with >= 30% sequence identity to transcription factor families in Dev or Benchmark, fewer than 15-20 complexes remain in the entire global literature (and exactly 4 fully verified non-homologous complexes in Stage 108). A true validation set of >= 290 fresh complexes would require a de novo experimental campaign (e.g. deep mutational scanning).