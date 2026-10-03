# Stage 9 Data Integrity & Cleanup Audit

## Executive Summary

Following the comprehensive Stage 8 repository consolidation, an end-to-end data integrity audit was conducted to verify that:
1. Core structural dataset files, tables, and inventories remain intact.
2. Structure paths in `data/raw/pdb/` and `data/raw/expanded_pdbs/` are accessible and valid.
3. No legacy $\Delta\Delta G$, binding affinity, or obsolete code has leaked back into active pipelines.
4. Dataset checksums and record counts confirm zero corruption.

---

## 1. Core Dataset Integrity & File Checksums

| Dataset Path | Size (Bytes) | SHA-256 (Prefix) | Record Count | Integrity Status |
| :--- | :---: | :---: | :---: | :--- |
| `data/structural/structural_target_dataset.parquet` | 138,302 | `97e9443f7e90bfce` | 1,128 | VERIFIED / INTACT |
| `data/structural/structural_splits.parquet` | 30,147 | `70c8cec75b9db986` | 1,128 | VERIFIED / INTACT |
| `data/structural/structural_ml_master_stage5.parquet` | 157,464 | `69186fb40a87a339` | 1,128 | VERIFIED / INTACT |
| `data/structural/contact_edges_dataset.parquet` | 150,397 | `1b2418b886047a8d` | 6,323 | VERIFIED / INTACT |
| `data/structural/stage6_multiscale_features.parquet` | 55,519 | `8d7ebacd850e8115` | 1,128 | VERIFIED / INTACT |
| `data/structural/stage5_retrieval_features.parquet` | 35,524 | `b26eb5285d3f1294` | 1,128 | VERIFIED / INTACT |
| `data/structural/structure_inventory.parquet` | 119,312 | `2daec47d18eaf7ee` | 1,128 | VERIFIED / INTACT |
| `data/structural/frozen_benchmark_manifest_stage9.csv` | 3,842 | `00fbe9e3776b6ef5` | 26 | VERIFIED / CANONICAL |

All core data tables match their pre-cleanup records exactly.

---

## 2. Structure Inventory & Coordinate Path Verification

All 26 experimental test pairs were checked against the local filesystem:
- 8 initial WT PDB structures verified present in `data/raw/pdb/` (`1a73.pdb`, `1aay.pdb`, `1u0c.pdb`, `2gih.pdb`, `3kxt.pdb`, `3wts.pdb`, `3wtt.pdb`, `6b0q.pdb`).
- 4 expanded WT PDB structures verified present in `data/raw/expanded_pdbs/` (`1crx.pdb`, `1ouq.pdb`, `1xns.pdb`, `2vs8.pdb`).
- All 10 mutant co-crystal PDB structures verified present in `data/raw/pdb/` and `data/raw/expanded_pdbs/`.
- Coordinate parsing and backbone alignment algorithms operate identically without errors.

---

## 3. Absence of Legacy $\Delta\Delta G$ Content

An automated repository scan confirmed:
- Zero active scripts in `scripts/structural/` contain `ddg` or `binding_affinity`.
- All models, objective functions, loss functions, and evaluation metrics are exclusively dedicated to mutation-induced structural perturbations.
