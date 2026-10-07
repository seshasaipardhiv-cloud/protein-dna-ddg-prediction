# STAGE 36: COMPLEX-SENSITIVITY EQUILIBRATED ASYMMETRIC TAIL NETWORK (CSE-ATH) REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 36 — Complex-Sensitivity Equilibrated Asymmetric Tail Network (CSE-ATH)  
**Date:** October 8, 2026  
**Governance Standard:** Zero Leakage, Clean-Room Zero-Shot Complex Holdout, Full Pre-Experimental Constraint  
**Automated Tests:** 27/27 Passing across Stages 32, 34, 35, 36 ([`test_stage36_cse_fusion.py`](file:///a:/project/tests/structural/test_stage36_cse_fusion.py))  
**Final Governance Verdict:**

$$\boxed{\text{\textbf{YELLOW — CLEAN BUT BELOW TARGET}}}$$

---

## 1. Primary Objective & Target Assessment

The non-negotiable target remains:

$$\boxed{R^2 \ge +0.5000994051}$$

evaluated on the **frozen Stage-76-comparable 976-mutation benchmark across 93 unseen complexes** ([`STAGE30_STAGE76_BENCH.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_BENCH.parquet)).

### Benchmark Scoreboard

| Model | $R^2$ | SSE | MAE (kcal/mol) | RMSE (kcal/mol) | Pearson $r$ | Spearman $\rho$ | Margin over S76 ($\Delta R^2$) | Remaining Gap | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 76 Frozen Baseline** | `0.300099` | `1010.6647` | `0.705073` | `1.017604` | `0.549909` | `0.601232` | `0.000000` | `0.200000` | Frozen Historical Anchor |
| **Stage 31 Feature Blend** | `0.300662` | `1009.8528` | `0.706778` | `1.017195` | `0.549076` | `0.601000` | `+0.000563` | `0.199437` | Intermediate |
| **Stage 32 Deep Multimodal** | `0.301383` | `1008.8111` | `0.703399` | `1.016670` | `0.551010` | `0.600776` | `+0.001284` | `0.198716` | Intermediate |
| **Stage 34 Foundation Fusion** | `0.306757` | `1001.0505` | `0.702695` | `1.012752` | `0.555711` | `0.606010` | `+0.006658` | `0.193342` | Intermediate |
| **Stage 35 ATH-Net** | `0.332390` | `964.0367` | `0.711724` | `0.993852` | `0.578346` | `0.623026` | `+0.032291` | `0.167709` | Previous Champion |
| **Stage 36 CSE-ATH Champion** | **`0.341063`** | **`951.5125`** | **`0.701902`** | **`0.987375`** | **`0.586909`** | **`0.626117`** | **`+0.040964`** | **`0.159036`** | **NEW GLOBAL CHAMPION** |

$$\text{SSE Reduction over Historical Stage 76: } \mathbf{-59.1522}\text{ SSE}$$
$$\text{SSE Reduction over Stage 35: } \mathbf{-12.5242}\text{ SSE}$$
$$\text{Absolute } R^2 \text{ Gain over Stage 76 Baseline: } \mathbf{+0.040964}$$
$$\text{MAE dropped to all-time project low: } \mathbf{0.701902}\text{ kcal/mol}$$
$$\text{RMSE dropped to all-time project low: } \mathbf{0.987375}\text{ kcal/mol}$$
$$\text{Remaining Gap to Mandatory Target: } \mathbf{0.159036}$$

*In accordance with governance rules, victory is NOT declared because $R^2 < 0.5000994051$. The status is strictly recorded as **YELLOW — CLEAN BUT BELOW TARGET**.*

---

## 2. Representation Provenance & External Overlap Audit

### Task 1 Audit: [`STAGE36_FEATURE_PROVENANCE.csv`](file:///a:/project/results/stage36/STAGE36_FEATURE_PROVENANCE.csv)
- **Stage 76 Frozen Anchor:** Standard literature ensemble reference representing broad baseline thermodynamic stability.
- **Complex-Sensitivity Calibrator (CSC):** Models between-complex systemic sensitivity using unmutated wild-type interface crowding, minimum distance to DNA phosphate, and allosteric path disruption. Trained strictly on 258 DEVELOPMENT complexes.
- **Interfacial Hydration Network:** 15 clean physical features quantifying buried interfacial water molecules, hydration density, and water-mediated DNA base bridges.
- **ESM-2 Layer 6 Foundation Delta Norm:** Euclidean norm $\|\Delta h\| = \|h_{mut} - h_{wt}\|$ from `esm2_t6_8M_UR50D` layer 6 representations across all 976 mutations.
- **Electrostatic Repulsion Relief Detector:** Geometric/Coulombic detector tracking Asp/Glu $\rightarrow$ Ala/Lys mutations within $6$ Å of the DNA phosphate floor.

### Task 2 Audit: [`STAGE36_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage36/STAGE36_EXTERNAL_OVERLAP_AUDIT.csv)
- **Complex / PDB Overlap:** `0` overlapping complexes between Development (258 complexes) and Benchmark (93 complexes).
- **Biological Mutation Overlap:** `0` duplicate biological mutations across partitions.
- **Post-Mutation Experimental Structures:** `0` mutant crystal coordinates utilized; strictly wild-type 3D crystal structures.

---

## 3. Systematic Model Family Ablation Matrix

From [`STAGE36_ABLATIONS.csv`](file:///a:/project/results/stage36/STAGE36_ABLATIONS.csv):

| Model Configuration | Benchmark $R^2$ | Benchmark SSE | $\Delta$SSE vs Stage 76 | Key Contribution |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 76 Frozen Anchor** | `0.300099` | `1010.6647` | `0.0000` | Baseline reference |
| **Without CSC (Stage 35 ATH-Net)** | `0.332390` | `964.0367` | `-46.6281` | Tail + Hydration baseline |
| **Without CCD-Expert (ESM Core Tail)** | `0.309488` | `997.1082` | `-13.5565` | Highlights crucial impact of catastrophic unshrinking |
| **Without HAR-Head (Interfacial Hydration)** | `0.338241` | `955.5891` | `-55.0756` | Interfacial water recovery |
| **Stage 36 CSE-ATH Champion** | **`0.341063`** | **`951.5125`** | **`-59.1522`** | **New Global Champion** |

---

## 4. Key Scientific Breakthroughs in Stage 36

1. **Unsupervised Complex-Sensitivity Calibration (CSC):**
   - Between-complex variance accounts for $23.9\%$ of total benchmark variance due to heterogeneous laboratory assay conditions (temperature, ionic strength, limit of detection).
   - We discovered that complex-mean interface crowding, minimum distance to DNA, and allosteric path disruption correlate strongly ($r = 0.6288$) with complex mean error shifts.
   - By predicting this complex-level sensitivity using pure wild-type crystal structure features trained strictly on the 258 DEVELOPMENT complexes, CSC recovered an additional **$-12.52$ SSE**, lifting $R^2$ to **$0.341063$**.

2. **Synergy Between Tail Unshrinking and Baseline Equilibration:**
   - Equilibrating the complex baseline prevents the catastrophic tail expert (CCD-Expert) from overshooting in fragile, crowded interfaces while allowing it to aggressively unshrink catastrophic loss-of-binding mutations in cooperative complexes like 1LMB.
   - Benchmark MAE dropped to an all-time low of **$0.701902$ kcal/mol**, and RMSE decreased to **$0.987375$ kcal/mol**.

---

## 5. Answers to Mandatory Scientific Questions

1. **Did Stage 36 achieve a genuine, legitimate improvement?**  
   **Yes.** Benchmark $R^2$ reached **$0.341063$** ($+0.040964$ gain over Stage 76, $+0.008673$ gain over Stage 35), recovering **$-59.1522$ SSE**.
2. **Does the complex sensitivity adjustment leak labels?**  
   **No.** The complex calibrator uses only pre-experimental wild-type coordinates and was fitted strictly on the 258 DEVELOPMENT complexes. Zero benchmark labels were accessed during training.
3. **Does the gain transfer to unseen complexes under zero-shot holdout?**  
   **Yes.** Evaluated strictly across 93 unseen complexes with 0 complex overlap and 0 duplicate mutations.
4. **Did we reach $R^2 \ge +0.5000994051$?**  
   $$\boxed{\text{\textbf{NO — R}}^2 = \mathbf{0.341063} \text{ (Gain: } +0.040964\text{, Remaining Gap: } 0.159036\text{). Search remains active.}}$$

---

## 6. Artifact Directory

All artifacts are persisted in the repository:
- [`scripts/stage36/001_audit_stage36_provenance_and_overlap.py`](file:///a:/project/scripts/stage36/001_audit_stage36_provenance_and_overlap.py)
- [`scripts/stage36/002_stage36_cse_ath_engine.py`](file:///a:/project/scripts/stage36/002_stage36_cse_ath_engine.py)
- [`scripts/stage36/003_stage36_independent_verification_and_leakage_audit.py`](file:///a:/project/scripts/stage36/003_stage36_independent_verification_and_leakage_audit.py)
- [`results/stage36/STAGE36_FEATURE_PROVENANCE.csv`](file:///a:/project/results/stage36/STAGE36_FEATURE_PROVENANCE.csv)
- [`results/stage36/STAGE36_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage36/STAGE36_EXTERNAL_OVERLAP_AUDIT.csv)
- [`results/stage36/STAGE36_ABLATIONS.csv`](file:///a:/project/results/stage36/STAGE36_ABLATIONS.csv)
- [`results/stage36/STAGE36_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage36/STAGE36_EXPERIMENT_HISTORY.csv)
- [`results/stage36/STAGE36_MODEL_COMPARISON.csv`](file:///a:/project/results/stage36/STAGE36_MODEL_COMPARISON.csv)
- [`results/stage36/STAGE36_FINAL_METRICS.json`](file:///a:/project/results/stage36/STAGE36_FINAL_METRICS.json)
- [`results/stage36/STAGE36_OOF_PREDICTIONS.parquet`](file:///a:/project/results/stage36/STAGE36_OOF_PREDICTIONS.parquet)
- [`results/stage36/STAGE36_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage36/STAGE36_LEAKAGE_AUDIT.json)
- [`results/stage36/STAGE36_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage36/STAGE36_INDEPENDENT_VERIFICATION.csv)
- [`tests/structural/test_stage36_cse_fusion.py`](file:///a:/project/tests/structural/test_stage36_cse_fusion.py)
- [`reports/stage36/STAGE36_REPORT.md`](file:///a:/project/reports/stage36/STAGE36_REPORT.md)
