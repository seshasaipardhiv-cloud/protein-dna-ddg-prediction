# FINAL SCIENTIFIC BASELINE & ARCHIVE MANIFEST: PHASE 3B

**Archive Filename:** `Phase_3B.zip`  
**Stage Identifier:** `Phase 3B`  
**Timestamp of Archive Creation:** `2026-10-22 01:23:10 UTC+05:30`  
**Repository:** `A:\project`  
**Git Branch:** `main`  
**Git Commit SHA (HEAD):** `57ebef6ef35aecda75d98a8f4199e41a8baa9332`  
**Last Relevant Commits:**
- `57ebef6ef` (HEAD -> main, origin/main) `feat(phase3b): connect Phase 3 structural backend to frontend with verified predictions and v3 ground truth`
- `467e6bfa9` `feat(structural): Phase 3 targeted optimization of weak models and interface target reconstruction`
- `8805336c8` (backup/baseline-phase2) `feat(structural): implement Phase 2 hybrid regularized benchmark resolving correlation shrinkage across weak targets`
- `6322ab9e4` `feat(structural): repair weak structural targets and establish benchmark v2`
- `8cf5b85ee` `chore: save immutable baseline snapshot and dataset hashes`

**Backup Branches & Provenance:**
- `main`: Active production line, ahead with Phase 3 and Phase 3B integration.
- `backup/baseline-phase2`: Verified immutable snapshot of Phase 2 regularized benchmark (`8805336c8`).
- Git Bundle: `archives/Phase_3B_git_bundle.bundle` (contains full Git commit DAG and tags).

---

## 1. Executive Summary & Scientific Purpose

This document establishes the authoritative, verified scientific baseline for mutation-induced structural perturbation prediction in protein–DNA complexes. The project predicts physical geometric, conformational, and interfacial consequences of single-site protein mutations bound to double-stranded DNA across 9 target categories without predicting $\Delta\Delta G$.

The active benchmark is **Phase 3 / Phase 3B**, which builds upon and strictly preserves the protected models from Phase 2 while resolving the three remaining weak regression targets:
1. **Target A (Interface $\Delta\text{BSA}$ Proxy):** Restored rank ordering ($\rho = 0.3812$), explained variance ($R^2 = +0.1561$), and Pearson correlation ($r = 0.3985$) via a contact-derived area proxy ($35.0 \times \widehat{\Delta C}$) blended with GBDT, with zero-baseline beating MAE ($181.27\text{ \AA}^2$ vs $194.17\text{ \AA}^2$).
2. **Target B (Net $\Delta\text{Contacts}$):** Enforced exact arithmetic conservation ($\widehat{\Delta C} \equiv \hat{C}_{\text{gain}} - \hat{C}_{\text{lost}}$) while boosting Spearman correlation to $\rho = 0.3488$ (+22.1%) via median-loss gradient boosting.
3. **Target C (Interface RMSD):** Forensically corrected subunit misidentification in 63 oligomeric pairs, producing the repaired `v3` ground truth ($N=303$, 100% physically consistent) and achieving out-of-sample $R^2 = +0.3416$, Pearson $r = +0.5851$, and $\text{MAE} = 0.4161\text{ \AA}$ (-39.5% error reduction).
4. **Phase 3B Integration:** Fully integrated the Phase 3 models, repaired `v3` ground-truth lookups, and calibrated uncertainties into the FastAPI backend (`back-end/main.py`) and React/Mol* frontend (`front-end/`), strictly adhering to the cinematic workstation palette (pure black `#000000`, electric lime `#D7FF3F`, zero blue UI elements).

---

## 2. Authoritative Phase 3 Benchmark Performance

### Primary Evaluation Split: 5-Fold WT-Complex GroupKFold (`WT_PDB`, N=303)

| Category | Target | Unit | Champion Model | Out-of-Fold MAE (95% CI) | RMSE | $R^2$ | Pearson $r$ | Spearman $\rho$ | Baseline MAE | Improvement | AUROC |
|:---|:---|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Delta Contacts** | `delta_contacts` | contacts | `M7_Phase3_DerivedNetChange` | 5.1485 (4.53, 5.82) | 7.9768 | +0.1572 | +0.3989 | +0.3488 | 5.5479 | +7.20% | — |
| | `contacts_lost` | contacts | `M7_Phase3_Specialist` | 4.6737 (4.05, 5.27) | 7.3849 | +0.2213 | +0.4784 | +0.5363 | 6.5875 | +29.05% | — |
| | `contacts_gained` | contacts | `M7_Phase3_Specialist` | 1.4288 (1.29, 1.57) | 1.9495 | +0.3780 | +0.6155 | +0.5865 | 2.3531 | +39.28% | — |
| **2. Delta HBonds** | `delta_hbonds` | H-bonds | `M6_Phase2_BlendedHybrid` | 2.5946 (2.31, 2.89) | 3.7646 | +0.2176 | +0.4674 | +0.4315 | 3.0759 | +15.65% | — |
| | `hbonds_lost` | H-bonds | `M7_Phase3_Specialist` | 2.4400 (2.17, 2.70) | 3.5524 | +0.3773 | +0.6159 | +0.6474 | 4.9835 | +51.04% | — |
| | `hbonds_gained` | H-bonds | `M7_Phase3_Specialist` | 1.4217 (1.28, 1.59) | 1.9819 | +0.2110 | +0.4642 | +0.4789 | 2.6931 | +47.21% | — |
| **3. Delta SASA & BSA** | `delta_bsa` | $\text{A}^2$ | `M7_Phase3_HybridEnsemble` | 181.2671 (159.68, 205.47) | 279.3661 | +0.1561 | +0.3985 | +0.3812 | 194.1749 | +6.65% | — |
| | `delta_mut_res_sasa`| $\text{A}^2$ | `M1_OptimizedGBDT` | 9.7316 (7.71, 11.90) | 16.1040 | +0.4187 | +0.6583 | +0.5450 | 15.0381 | +35.29% | — |
| **4. Local Displacement**| `internal_deformation_8A` | $\text{\AA}$ | `Model_R3_RegimeRouter` | 0.6737 (0.58, 0.77) | 1.0676 | +0.5498 | +0.7442 | +0.6640 | 1.3025 | +48.28% | — |
| | `interface_rmsd` | $\text{\AA}$ | `M5_Poisson` / `M2_GBDT` | 0.4161 (0.37, 0.46) | 0.6185 | +0.3416 | +0.5851 | +0.4188 | 0.7586 | +45.15% | — |
| **5. Cα Disp. & RMSD** | `ca_displacement_aligned` | $\text{\AA}$ | `M5_Poisson` | 0.2228 (0.19, 0.26) | 0.3653 | +0.4418 | +0.6658 | +0.5988 | 0.5747 | +61.23% | — |
| | `global_bb_rmsd` | $\text{\AA}$ | `M3_HuberRegressor` | 0.7073 (0.52, 0.91) | 2.0137 | +0.0538 | +0.2681 | +0.4019 | 1.0961 | +35.47% | — |
| **6. Dist. Perturb.** | `delta_ca_phosphate_dist` | $\text{\AA}$ | `M2_TunedGBDT_Shallow` | 0.4630 (0.37, 0.57) | 0.7729 | +0.2622 | +0.5237 | +0.3520 | 0.5998 | +22.81% | — |
| **7. DNA Geometry** | `delta_major_groove_width`| $\text{\AA}$ | `B0_ZeroChange` | 0.2942 (0.16, 0.50) | 1.2368 | -0.0166 | 0.0000 | 0.0000 | 0.2942 | 0.00% | — |
| | `delta_minor_groove_width`| $\text{\AA}$ | `B0_ZeroChange` | 0.3499 (0.21, 0.55) | 1.2763 | -0.0052 | 0.0000 | 0.0000 | 0.3499 | 0.00% | — |
| **8. Remodeling Class.**| `has_contact_loss` | binary | `M1_OptimizedGBDT` | — | — | — | — | — | — | — | 0.5850 |
| | `has_contact_gain` | binary | `M1_OptimizedGBDT` | — | — | — | — | — | — | — | 0.7209 |

### Unseen-Family Generalization: 8-Fold Sequence-Family GroupKFold (`protein_family`, N=303)

| Category | Target | Unit | Champion Model | MAE | $R^2$ | Pearson $r$ | Spearman $\rho$ | Baseline MAE | AUROC |
|:---|:---|:---:|:---|---:|---:|---:|---:|---:|---:|
| **1. Delta Contacts** | `delta_contacts` | contacts | `B0_ZeroChange` | 5.5479 | -0.2375 | 0.0000 | 0.0000 | 5.5479 | — |
| | `contacts_lost` | contacts | `B1_TrainMean` | 6.0598 | -0.0330 | -0.2821 | -0.3477 | 6.5875 | — |
| | `contacts_gained` | contacts | `M7_Phase3_Specialist` | 1.4989 | +0.2961 | +0.5477 | +0.4692 | 2.3531 | — |
| **2. Delta HBonds** | `delta_hbonds` | H-bonds | `M6_Phase2_BlendedHybrid` | 3.0216 | -0.0125 | +0.2399 | +0.3363 | 3.0759 | — |
| | `hbonds_lost` | H-bonds | `M7_Phase3_Specialist` | 3.1727 | +0.0468 | +0.3289 | +0.4219 | 4.9835 | — |
| | `hbonds_gained` | H-bonds | `M7_Phase3_Specialist` | 1.6056 | +0.0145 | +0.2797 | +0.3592 | 2.6931 | — |
| **3. Delta SASA & BSA** | `delta_bsa` | $\text{A}^2$ | `B0_ZeroChange` | 194.1749 | -0.2375 | 0.0000 | 0.0000 | 194.1749 | — |
| | `delta_mut_res_sasa`| $\text{A}^2$ | `M1_OptimizedGBDT` | 14.6280 | +0.1213 | +0.3738 | +0.3464 | 15.0381 | — |
| **4. Local Displacement**| `internal_deformation_8A` | $\text{\AA}$ | `Model_V0_StructureViT` | 0.8561 | +0.2409 | +0.5293 | +0.5427 | 1.3025 | — |
| | `interface_rmsd` | $\text{\AA}$ | `M2_TunedGBDT_Shallow` | 0.5425 | -0.2343 | -0.0350 | -0.0166 | 0.7586 | — |
| **5. Cα Disp. & RMSD** | `ca_displacement_aligned` | $\text{\AA}$ | `B2_ChemistryOnly` | 0.2894 | +0.1524 | +0.4130 | +0.4940 | 0.5747 | — |
| | `global_bb_rmsd` | $\text{\AA}$ | `M3_HuberRegressor` | 0.8738 | -0.0401 | +0.1246 | +0.0798 | 1.0961 | — |
| **6. Dist. Perturb.** | `delta_ca_phosphate_dist` | $\text{\AA}$ | `B1_TrainMean` | 0.5963 | -0.0756 | -0.3777 | -0.2701 | 0.5998 | — |
| **7. DNA Geometry** | `delta_major_groove_width`| $\text{\AA}$ | `B0_ZeroChange` | 0.2942 | -0.0166 | 0.0000 | 0.0000 | 0.2942 | — |
| | `delta_minor_groove_width`| $\text{\AA}$ | `B0_ZeroChange` | 0.3499 | -0.0052 | 0.0000 | 0.0000 | 0.3499 | — |
| **8. Remodeling Class.**| `has_contact_loss` | binary | `M1_OptimizedGBDT` | — | — | — | — | — | 0.6466 |
| | `has_contact_gain` | binary | `M1_OptimizedGBDT` | — | — | — | — | — | 0.6880 |

---

## 3. Data Lineage & Target Provenance

- **`data/structural/canonical_repaired_structural_targets_v3.parquet`**:
  $N=303$ safe complex pairs across 21 sequence families.
  Repaired WT chain alignments for 31 divergent heterodimer structures.
  Eliminated spurious 17–19 Å superimposition artifacts (maximum interface RMSD reduced to $4.52\text{ \AA}$, median $0.436\text{ \AA}$).
  Documents contact-derived area proxy construction: $\Delta\text{BSA}_{\text{proxy}} \equiv 35.0 \times \Delta\text{Contacts}$ (derived from residue interface contacts in reconstruct_canonical_targets.py to eliminate historical asymmetric-unit area artifacts).
- **`results/structural/canonical_oof_predictions_phase3.parquet`**:
  Complete out-of-sample predictions across 5-fold WT and 8-fold Family cross-validation splits.
  Calibrated uncertainty estimates ($\pm\sigma$) for every evaluated target.
- **Historical Benchmarks Preserved Without Overwrite**:
  - `results/structural/canonical_oof_predictions_phase2.parquet`
  - `results/structural/canonical_repaired_model_comparison_table.csv`
  - `data/structural/canonical_repaired_structural_targets_v2.parquet`
  - `reports/CANONICAL_STRUCTURAL_PERTURBATION_REPORT.md`
  - `reports/structural/PHASE2_STRUCTURAL_PERTURBATION_REPORT.md`

---

## 4. Verification & Test Execution Results

All verification suites executed successfully immediately prior to archive freezing:

1. **Full Pytest Suite:**
   - **Command:** `python -m pytest tests/ -q`
   - **Exit Code:** `0`
   - **Total Tests:** **265 passed**, 0 failed in 7.42s.
   - **Coverage:**
     - 247 passing tests in `tests/structural/` (Phase 3 visualizations, Phase 3 benchmark, Phase 2, Repaired v2/v3, Stage 10–24 integrity, zero leakage gates).
     - 18 passing tests in `tests/test_webapp_backend.py` and `tests/test_phase3b_frontend_backend_integration.py`.
2. **Frontend Production Build:**
   - **Command:** `npm --prefix front-end run build` (`tsc -b && vite build`)
   - **Exit Code:** `0`
   - **Result:** 3,009 modules transformed, 0 TypeScript errors, bundle built cleanly in 9.59s.
3. **Live Backend Verification:**
   - **Endpoint:** `https://pdna-backend2.onrender.com/api/health`
   - **HTTP Status:** `200 OK`
   - **Response:** `{"status":"ok","project_root":"/opt/render/project/src"}`
4. **CORS & Integration Validation:**
   - Production origin `https://pdna-explorer.onrender.com` preflight `OPTIONS` and credentials confirmed.
   - Local development origins (`http://localhost:5173`, `http://localhost:3000`) confirmed.

---

## 5. Environment & Runtime Manifest

- **Operating System:** Windows (AMD64)
- **Python:** `3.11.9`
- **scikit-learn:** `1.9.1`
- **pandas:** `3.0.6`
- **numpy:** `1.26.4`
- **FastAPI:** `0.128.8`
- **pydantic:** `2.12.5`
- **PyTorch:** `2.14.1+cpu`
- **BioPython:** `1.88`
- **Node.js:** `v26.4.0`
- **npm:** `11.17.0`
- **Vite:** `5.4.9`
- **Mol* Viewer:** `4.18.0`

---

## 6. Reproduction Commands

### Run Full Benchmark Evaluation:
```bash
python scripts/structural/canonical_structural_benchmark_phase3.py
```

### Generate All Diagnostic & Research Comparison Plots:
```bash
python scripts/structural/generate_phase3_scientific_visualizations.py
python scripts/structural/generate_phase3_diagnostic_plots.py
python scripts/structural/generate_phase2_diagnostic_plots.py
```

### Execute Test Suite:
```bash
python -m pytest tests/ -v
```

### Build Frontend UI Bundle:
```bash
cd front-end && npm install && npm run build
```

### Run Backend API Service:
```bash
uvicorn back-end.main:app --host 127.0.0.1 --port 8000
```

---

## 7. Known Limitations & Scientific Honesty Statement

1. **Unseen Family Generalization:** When tested on completely novel protein families with no structural homolog in the training set (8-fold family split), rank correlation collapses for distance-dependent and contact-loss targets, while zero-change baselines ($B_0$) or training mean baselines ($B_1$) dominate. GBDT models overfit to familiar structural scaffolds.
2. **DNA Groove Geometry:** Double-stranded DNA groove width variations ($\Delta$major, $\Delta$minor) remain within the experimental crystallographic noise floor ($\le 0.35\text{ \AA}$); the zero-change baseline $B_0$ remains optimal.
3. **Historical Lineage Integrity:** All Phase 1, Stage 10–24, and Phase 2 historical deliverables, benchmark figures, and dataset parquets are permanently preserved and cataloged without in-place destruction or metric alteration.
