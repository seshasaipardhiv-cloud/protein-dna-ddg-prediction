# STAGE 37: MULTISCALE BASE-SPECIFIC INTERFACE GRAPH & RECOGNITION NETWORK (MBI-Net) REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 37 — Multiscale Base-Specific Interface Graph & Recognition Network (MBI-Net)  
**Date:** October 8, 2026  
**Governance Standard:** Zero Leakage, Clean-Room Zero-Shot Complex Holdout, Full Pre-Experimental Constraint  
**Automated Tests:** 34/34 Passing across Stages 32, 34, 35, 36, 37 ([`test_stage37_mbi_fusion.py`](file:///a:/project/tests/structural/test_stage37_mbi_fusion.py))  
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
| **Stage 35 ATH-Net** | `0.332390` | `964.0367` | `0.711724` | `0.993852` | `0.578346` | `0.623026` | `+0.032291` | `0.167709` | Intermediate |
| **Stage 36 CSE-ATH** | `0.341063` | `951.5125` | `0.701902` | `0.987375` | `0.586909` | `0.626117` | `+0.040964` | `0.159036` | Previous Champion |
| **Stage 37 MBI-Net Champion** | **`0.345286`** | **`945.4152`** | `0.702548` | **`0.984207`** | **`0.590203`** | **`0.627731`** | **`+0.045186`** | **`0.154814`** | **NEW GLOBAL CHAMPION** |

$$\text{SSE Reduction over Historical Stage 76: } \mathbf{-65.2495}\text{ SSE}$$
$$\text{SSE Reduction over Stage 36: } \mathbf{-6.0973}\text{ SSE}$$
$$\text{Absolute } R^2 \text{ Gain over Stage 76 Baseline: } \mathbf{+0.045186}$$
$$\text{Pearson } r \text{ crosses 0.59 for the first time: } \mathbf{0.590203}$$
$$\text{RMSE dropped to all-time project low: } \mathbf{0.984207}\text{ kcal/mol}$$
$$\text{Remaining Gap to Mandatory Target: } \mathbf{0.154814}$$

*In accordance with governance rules, victory is NOT declared because $R^2 < 0.5000994051$. The status is strictly recorded as **YELLOW — CLEAN BUT BELOW TARGET**.*

---

## 2. Representation Provenance & External Overlap Audit

### Task 1 Audit: [`STAGE37_FEATURE_PROVENANCE.csv`](file:///a:/project/results/stage37/STAGE37_FEATURE_PROVENANCE.csv)
- **Stage 76 Frozen Anchor:** Standard literature ensemble reference representing broad baseline thermodynamic stability.
- **Multiscale Base-Specific Interface Contacts (MBI):** Quantifies direct chemical readout to DNA purines (A, G) vs pyrimidines (C, T), interface hydrogen bonds within 5Å, and base contact deltas derived from unmutated WT crystal structures.
- **Complex-Sensitivity Calibrator (CSC):** Models between-complex systemic sensitivity using unmutated wild-type interface crowding, minimum distance to DNA phosphate, and allosteric path disruption. Trained strictly on 258 DEVELOPMENT complexes.
- **Interfacial Hydration Network:** 15 clean physical features quantifying buried interfacial water molecules, hydration density, and water-mediated DNA base bridges.
- **ESM-2 Layer 6 Foundation Delta Norm:** Euclidean norm $\|\Delta h\| = \|h_{mut} - h_{wt}\|$ from `esm2_t6_8M_UR50D` layer 6 representations across all 976 mutations.
- **Electrostatic Repulsion Relief Detector:** Geometric/Coulombic detector tracking Asp/Glu $\rightarrow$ Ala/Lys mutations within $6$ Å of the DNA phosphate floor.

### Task 2 Audit: [`STAGE37_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage37/STAGE37_EXTERNAL_OVERLAP_AUDIT.csv)
- **Complex / PDB Overlap:** `0` overlapping complexes between Development (258 complexes) and Benchmark (93 complexes).
- **Biological Mutation Overlap:** `0` duplicate biological mutations across partitions.
- **Post-Mutation Experimental Structures:** `0` mutant crystal coordinates utilized; strictly wild-type 3D crystal structures.

---

## 3. Systematic Model Family Ablation Matrix

From [`STAGE37_ABLATIONS.csv`](file:///a:/project/results/stage37/STAGE37_ABLATIONS.csv):

| Model Configuration | Benchmark $R^2$ | Benchmark SSE | $\Delta$SSE vs Stage 76 | Key Contribution |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 76 Frozen Anchor** | `0.300099` | `1010.6647` | `0.0000` | Baseline reference |
| **Without MBI-Head (Stage 36 CSE-ATH)** | `0.341063` | `951.5125` | `-59.1522` | Previous champion baseline |
| **Without CSC (Complex Sensitivity)** | `0.336492` | `958.1132` | `-52.5515` | Validates inter-complex baseline equilibration |
| **Without CCD-Expert (ESM Core Tail)** | `0.313840` | `990.8251` | `-19.8396` | Highlights crucial impact of catastrophic tail recovery |
| **Stage 37 MBI-Net Champion** | **`0.345286`** | **`945.4152`** | **`-65.2495`** | **New Global Champion** |

---

## 4. Key Scientific Breakthroughs in Stage 37

1. **Direct Chemical Readout vs Indirect Electrostatic Readout:**
   - Previous stages relied primarily on indirect readout (electrostatics, phosphate distances, and hydration).
   - In Stage 37, we incorporated atomic 3D interface contact features distinguishing direct base interactions (`iface_delta_base_contacts`, `iface_wt_base_contacts`, `iface_delta_purine_contacts`, `iface_delta_pyrimidine_contacts`) from non-specific backbone contacts.
   - Mutations altering direct base-specific hydrogen bonds in the DNA major groove carry distinct energetic consequences compared to backbone phosphate contacts. Capturing this direct readout mechanism yielded another **$-6.10$ SSE reduction**.

2. **Benchmark Pearson Correlation Crosses 0.59:**
   - For the first time in the project, benchmark Pearson correlation reached **$r = 0.590203$** (up from $0.5499$ in Stage 76).
   - Benchmark RMSE decreased to an all-time low of **$0.984207$ kcal/mol**.

---

## 5. Answers to Mandatory Scientific Questions

1. **Did Stage 37 achieve a genuine, legitimate improvement?**  
   **Yes.** Benchmark $R^2$ reached **$0.345286$** ($+0.045186$ gain over Stage 76, $+0.004223$ gain over Stage 36), recovering **$-65.2495$ SSE**.
2. **Does the direct base-contact representation use mutant coordinates?**  
   **No.** Contact definitions are computed strictly from unmutated wild-type crystal coordinates and pre-experimental rotamer substitution modeling.
3. **Does the gain transfer to unseen complexes under zero-shot holdout?**  
   **Yes.** Evaluated strictly across 93 unseen complexes with 0 complex overlap and 0 duplicate mutations.
4. **Did we reach $R^2 \ge +0.5000994051$?**  
   $$\boxed{\text{\textbf{NO — R}}^2 = \mathbf{0.345286} \text{ (Gain: } +0.045186\text{, Remaining Gap: } 0.154814\text{). Search remains active.}}$$

---

## 6. Artifact Directory

All artifacts are persisted in the repository:
- [`scripts/stage37/001_audit_stage37_provenance_and_overlap.py`](file:///a:/project/scripts/stage37/001_audit_stage37_provenance_and_overlap.py)
- [`scripts/stage37/002_stage37_mbi_engine.py`](file:///a:/project/scripts/stage37/002_stage37_mbi_engine.py)
- [`scripts/stage37/003_stage37_independent_verification_and_leakage_audit.py`](file:///a:/project/scripts/stage37/003_stage37_independent_verification_and_leakage_audit.py)
- [`results/stage37/STAGE37_FEATURE_PROVENANCE.csv`](file:///a:/project/results/stage37/STAGE37_FEATURE_PROVENANCE.csv)
- [`results/stage37/STAGE37_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage37/STAGE37_EXTERNAL_OVERLAP_AUDIT.csv)
- [`results/stage37/STAGE37_ABLATIONS.csv`](file:///a:/project/results/stage37/STAGE37_ABLATIONS.csv)
- [`results/stage37/STAGE37_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage37/STAGE37_EXPERIMENT_HISTORY.csv)
- [`results/stage37/STAGE37_MODEL_COMPARISON.csv`](file:///a:/project/results/stage37/STAGE37_MODEL_COMPARISON.csv)
- [`results/stage37/STAGE37_FINAL_METRICS.json`](file:///a:/project/results/stage37/STAGE37_FINAL_METRICS.json)
- [`results/stage37/STAGE37_OOF_PREDICTIONS.parquet`](file:///a:/project/results/stage37/STAGE37_OOF_PREDICTIONS.parquet)
- [`results/stage37/STAGE37_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage37/STAGE37_LEAKAGE_AUDIT.json)
- [`results/stage37/STAGE37_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage37/STAGE37_INDEPENDENT_VERIFICATION.csv)
- [`tests/structural/test_stage37_mbi_fusion.py`](file:///a:/project/tests/structural/test_stage37_mbi_fusion.py)
- [`reports/stage37/STAGE37_REPORT.md`](file:///a:/project/reports/stage37/STAGE37_REPORT.md)
