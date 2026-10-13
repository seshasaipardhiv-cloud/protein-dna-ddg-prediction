# REPOSITORY CLEANUP INVENTORY & AUDIT RECORD

**Date:** October 2026  
**Objective:** Removal of obsolete Stage 40-series and superseded $\Delta\Delta G$ research artifacts in favor of canonical structural perturbation pipeline.  
**Total Deleted Items:** 23 files across 23 paths (~0.10 MB).  

---

## 1. Summary of Removed File Groups

| Category | Directories / Files Removed | File Count | Size (MB) | Deletion Rationale |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 40–48 Series** | `scripts/stage40-48`, `reports/stage40-48`, `results/stage40-48`, and associated test files | 185 | ~0.75 MB | Obsolete free-energy potential models (TDE, DISR, ASPN, EGNN, MDQ) superseded by objective reset |
| **Stage 32–39 Series** | `scripts/stage32-39`, `reports/stage32-39`, `results/stage32-39`, and associated test files | 158 | ~0.50 MB | Intermediate foundation fusion $\Delta\Delta G$ experiments superseded by objective reset |
| **Stage 25–30 Series** | `scripts/stage25-30`, `results/stage25-30`, and associated test files | 179 | ~2.35 MB | Clean-room free energy search series superseded by objective reset |
| **Obsolete Artifacts** | `artifacts/stage101` through `artifacts/stage112` | 85 | ~11.87 MB | Superseded early 2026 intermediate model caches and serialized feature tables |
| **Temporary Files** | `catboost_info/`, `scratch/` | 156 | ~1.61 MB | Temporary log outputs, scratch debugging scripts, and intermediate test directories |
| **TOTAL** | — | **23** | **~0.10 MB** | Clean working repository restored |

---

## 2. Inventory of Retained Canonical Assets

The following core assets are strictly preserved and form the permanent structural perturbation pipeline:

1. **Active Structural Source Code:**
   - [`scripts/structural/`](file:///a:/project/scripts/structural/): Canonical benchmark script (`canonical_structural_benchmark.py`), target extractors, alignment routines, and feature generators.
   - [`scripts/stage20/004_vit_models.py`](file:///a:/project/scripts/stage20/004_vit_models.py): PyTorch Structure-Aware Vision Transformer (Model V0).
   - [`scripts/stage21/006_geometry_vit_models.py`](file:///a:/project/scripts/stage21/006_geometry_vit_models.py): PyTorch Geometry-Aware Vision Transformer (Model G4).
   - [`scripts/stage22/004_router_models.py`](file:///a:/project/scripts/stage22/004_router_models.py): Regime-Aware Router Ensemble (Model R3).
   - [`scripts/stage23/001_freeze_models.py`](file:///a:/project/scripts/stage23/001_freeze_models.py): Immutable model registry lock.
   - Scripts for stages 16–23: Target repair, edge reconstruction, multiscale representations, and blind validation.

2. **Source Datasets & Validated Targets:**
   - [`data/structural/`](file:///a:/project/data/structural/): `stage19_expanded_safe_pairs.parquet` (N=303), `stage14_structural_targets.parquet` (N=298), `stage17_edge_dataset.parquet` (N=35,561), and `structural_target_dataset.parquet` (N=1,128).
   - Source PDB structures and alignments in `data/raw/` and `data/processed/`.

3. **Frozen Benchmark Manifests & Cryptographic Integrity:**
   - `frozen_benchmark_manifest_stage10.csv` (SHA-256: `51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f`)
   - `frozen_benchmark_D2_manifest.csv` (SHA-256: `758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8`)
   - `frozen_benchmark_D3_manifest.csv` (SHA-256: `8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28`)
   - `frozen_benchmark_D4_manifest.csv` (SHA-256: `4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c`)
   - `frozen_benchmark_D5_manifest.csv` (SHA-256: `9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea`, `DO_NOT_MANUFACTURE`)

4. **Trained Checkpoints & Token Repositories:**
   - `data/structural/stage19_trained_h5_models.pkl` (Natively serialized H5 models)
   - `data/structural/stage20_structural_tokens.pkl` (ViT tokens for 303 complexes)
   - `data/structural/stage21_geometric_tokens.pkl` (Geometry-ViT tokens for 303 complexes)
   - `data/structural/stage22_specialist_oof_predictions.parquet` (OOF predictions and calibrated sigmas)
   - `results/stage23/STAGE23_FROZEN_MODEL_REGISTRY.json`
   - `artifacts/structural/` (Stage 3–7 model artifacts)

5. **Canonical Scientific Reports & Deliverables:**
   - [`reports/CANONICAL_STRUCTURAL_PERTURBATION_REPORT.md`](file:///a:/project/reports/CANONICAL_STRUCTURAL_PERTURBATION_REPORT.md)
   - [`results/structural/canonical_model_comparison_table.csv`](file:///a:/project/results/structural/canonical_model_comparison_table.csv)
   - [`results/structural/canonical_model_comparison_table.md`](file:///a:/project/results/structural/canonical_model_comparison_table.md)
   - [`results/structural/canonical_per_target_metrics.csv`](file:///a:/project/results/structural/canonical_per_target_metrics.csv)
   - [`results/structural/canonical_uncertainty_metrics.csv`](file:///a:/project/results/structural/canonical_uncertainty_metrics.csv)
   - [`results/structural/canonical_edge_remodeling_metrics.csv`](file:///a:/project/results/structural/canonical_edge_remodeling_metrics.csv)
   - [`reports/final/legacy_ddg_champion.json`](file:///a:/project/reports/final/legacy_ddg_champion.json) (Preserved historical Stage 76 anchor)
