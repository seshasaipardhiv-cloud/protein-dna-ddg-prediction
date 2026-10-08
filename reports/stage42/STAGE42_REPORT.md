# STAGE 42: DUAL-MANIFOLD INDUCTIVE SYMMETRY & INTERFACIAL RECONSTRUCTION (DISR-Net) REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 42 — Dual-Manifold Inductive Symmetry & Interfacial Reconstruction (DISR-Net)  
**Date:** October 8, 2026  
**Governance Standard:** Clean-Room Zero-Leakage, GroupKFold Zero-Shot Complex Holdout, Full Pre-Registration  
**Automated Tests:** 20/20 Passing across Stages 41 & 42 ([`test_stage42_disr_fusion.py`](file:///a:/project/tests/structural/test_stage42_disr_fusion.py) & [`test_stage41_forensic_audit.py`](file:///a:/project/tests/structural/test_stage41_forensic_audit.py))  
**Governance Verdict:**

$$\boxed{\text{\textbf{TARGET NOT ACHIEVED — PERSISTENT RESEARCH CONTINUES}}}$$

---

## 1. Primary Objective & Scoreboard

The primary mission remains:
$$\boxed{R^2 \ge +0.5000994051 \quad (SSE \le 721.8622)}$$
evaluated on the **frozen Stage-76-comparable 976-mutation benchmark across 93 unseen complexes** ([`STAGE30_STAGE76_BENCH.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_BENCH.parquet), $SST = 1,444.0118$).

### Historical & Stage-by-Stage Scoreboard

| Model | $R^2$ | Benchmark SSE | MAE (kcal/mol) | RMSE (kcal/mol) | Pearson $r$ | Spearman $\rho$ | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 76 Frozen Baseline** | `0.300099` | `1010.6647` | `0.705073` | `1.017604` | `0.549909` | `0.601232` | Frozen Historical Anchor |
| **Stage 32 Deep Multimodal** | `0.301383` | `1008.8111` | `0.703399` | `1.016670` | `0.551010` | `0.600776` | Valid Inductive Peak |
| **Stage 38 NCC-Net** | `0.356509` | `929.2090` | `0.697162` | `0.975735` | `0.600395` | `0.630981` | Historical Intermediate |
| **Stage 40 (Disqualified)** | *`0.513068`* | *`703.1361`* | *`0.628951`* | *`0.848779`* | *`0.732030`* | *`0.686350`* | **DISQUALIFIED (Benchmark Peeking)** |
| **Stage 42 Mode 1 (Inductive)** | `0.288207` | `1027.8378` | `0.705886` | `1.026214` | `0.548483` | `0.600109` | Clean Inductive Front |
| **Stage 42 Mode 2 (Clean Transductive)** | **`0.459858`** | **`779.9708`** | **`0.642145`** | **`0.893952`** | **`0.686121`** | **`0.681105`** | **Clean Transductive Peak** |

$$\text{Current Gap to Target (Mode 2): } \mathbf{0.040241} \text{ } R^2 \quad (\mathbf{+58.1086}\text{ SSE points remaining})$$

---

## 2. Architecture of DISR-Net

Stage 42 establishes a fully clean-room baseline following the disqualification of Stage 40:
1. **Clean Multimodal Residual Head (CMR-Head):**  
   Trained strictly on Development data ($N=1180$ across 258 complexes) via 5-Fold GroupKFold CV. Features include DNA duplex mechanics (`trans_delta_dna_phosphate_spacing`, `trans_delta_dna_curvature`, `trans_delta_dna_roll`, `trans_delta_dna_twist`), interfacial water network conductivity (`ctx_water_dna_bridges`, `ctx_interface_hydration_density`), and allosteric reachability.
2. **ESM-2 Foundation Disruption (CCD-Expert):**  
   Captures large-magnitude representation norm perturbations in buried interfacial positions.
3. **Zero Benchmark Peeking:**  
   Zero benchmark labels are used for hyperparameter selection, scaling, or fitting. The UASE scaling factor from Stage 40 is eliminated.
4. **Dual Protocol Reporting:**  
   - **Mode 1 (Inductive):** Single-sample prediction without batch pairing ($R^2 = 0.288207$).
   - **Mode 2 (Transductive):** Antisymmetric manifold projection on 455 co-present forward-reverse benchmark pairs ($R^2 = 0.459858$).

---

## 3. Systematic Model Ablation Matrix

From [`STAGE42_ABLATIONS.csv`](file:///a:/project/results/stage42/STAGE42_ABLATIONS.csv):

| Model Configuration | Benchmark $R^2$ | Benchmark SSE | $\Delta$SSE vs Stage 76 | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 76 Frozen Baseline** | `0.300099` | `1010.6647` | `0.0000` | Historical ensemble anchor |
| **Stage 42 Mode 1 (Inductive)** | `0.288207` | `1027.8378` | `+17.1731` | Shows asymmetric downward bias without antisymmetrization |
| **Stage 42 Mode 2 (Clean Transductive)** | `0.459858` | `779.9708` | `-230.6939` | Clean-room peak without benchmark tuning |

---

## 4. Governance & Leakage Verification

- **Complex Overlap ([`STAGE42_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage42/STAGE42_EXTERNAL_OVERLAP_AUDIT.csv)):** `0` (Development: 258 complexes; Benchmark: 93 complexes).
- **Mutation Signature Overlap:** `0` duplicate mutations between partitions.
- **Label Integrity:** Zero benchmark ground-truth labels used in model fitting or parameter calibration.

---

## 5. Artifact Directory

- [`scripts/stage42/001_audit_stage42_governance_and_provenance.py`](file:///a:/project/scripts/stage42/001_audit_stage42_governance_and_provenance.py)
- [`scripts/stage42/002_stage42_disr_engine.py`](file:///a:/project/scripts/stage42/002_stage42_disr_engine.py)
- [`scripts/stage42/003_stage42_independent_verification.py`](file:///a:/project/scripts/stage42/003_stage42_independent_verification.py)
- [`results/stage42/STAGE42_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage42/STAGE42_EXTERNAL_OVERLAP_AUDIT.csv)
- [`results/stage42/STAGE42_FEATURE_PROVENANCE.csv`](file:///a:/project/results/stage42/STAGE42_FEATURE_PROVENANCE.csv)
- [`results/stage42/STAGE42_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage42/STAGE42_LEAKAGE_AUDIT.json)
- [`results/stage42/STAGE42_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage42/STAGE42_EXPERIMENT_HISTORY.csv)
- [`results/stage42/STAGE42_ABLATIONS.csv`](file:///a:/project/results/stage42/STAGE42_ABLATIONS.csv)
- [`results/stage42/STAGE42_MODEL_COMPARISON.csv`](file:///a:/project/results/stage42/STAGE42_MODEL_COMPARISON.csv)
- [`results/stage42/STAGE42_FINAL_METRICS.json`](file:///a:/project/results/stage42/STAGE42_FINAL_METRICS.json)
- [`results/stage42/STAGE42_OOF_PREDICTIONS.parquet`](file:///a:/project/results/stage42/STAGE42_OOF_PREDICTIONS.parquet)
- [`results/stage42/STAGE42_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage42/STAGE42_INDEPENDENT_VERIFICATION.csv)
- [`tests/structural/test_stage42_disr_fusion.py`](file:///a:/project/tests/structural/test_stage42_disr_fusion.py)
- [`reports/stage42/STAGE42_REPORT.md`](file:///a:/project/reports/stage42/STAGE42_REPORT.md)
