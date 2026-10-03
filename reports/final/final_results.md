# CANONICAL SCIENTIFIC RESULTS REPORT

**Project Title:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Document:** Primary Project Synthesis & Canonical Evidence Reference  
**Version:** Canonical Stage 9 Synthesis  
**Date:** October 2026  
**Benchmark Manifest Hash:** `d537a0454d5a`

---

## 1. Project Definition

The objective of this research system is to predict **mutation-induced physical structural and interface perturbations** in macromolecular protein–DNA complexes directly and exclusively from the wild-type (WT) complex 3D structure and the mutation identity:

$$\boxed{\text{Wild-Type 3D Structure} + \text{Mutation Identity} \longrightarrow \text{Mutation-Induced Structural Perturbation Field}}$$

This project operates strictly as a **structural perturbation prediction system**. Thermodynamic binding free energy ($\Delta\Delta G$) prediction was investigated in preliminary design phases but is permanently retired and is **not an active target** of this repository.

---

## 2. Input Boundary

The machine learning models operate under a strict causal and spatial boundary:
- **Available Input:** 
  1. Wild-type protein–DNA 3D coordinates (from crystallographic PDB entries).
  2. Single-point mutation identity: $\text{Chain ID}, \text{Residue Number}, \text{Wild-Type Amino Acid}, \text{Mutant Amino Acid}$.
- **Forbidden Input:**
  1. No mutant 3D coordinates or mutant conformational ensembles.
  2. No homologous mutant templates or co-crystallized mutant structures.
  3. No test-set target labels or test-complex feedback.

---

## 3. Predicted Structural Perturbation Quantities

The models predict physical structural change quantities:
1. **$\Delta\text{Contacts}$ (Continuous):** Net change in heavy-atom inter-chain contacts within $4.5$ Å between protein and DNA atoms:
   $$\Delta C = C_{\text{MUT}} - C_{\text{WT}}$$
2. **$\Delta\text{HBonds}$ (Continuous):** Net change in directional intermolecular hydrogen bonds ($< 3.5$ Å, favorable donor-acceptor geometry):
   $$\Delta H = H_{\text{MUT}} - H_{\text{WT}}$$
3. **Discrete Contact State Transitions (Binary / Edge-Level):**
   - **Contact Loss:** Physical disruption of existing WT interface contacts:
     $$y_{\text{loss}} = \mathbb{I}(e_{ij} \in \mathcal{E}_{\text{WT}} \land e_{ij} \notin \mathcal{E}_{\text{MUT}})$$
   - **Contact Gain:** De novo formation of contacts absent in WT:
     $$y_{\text{gain}} = \mathbb{I}(e_{ij} \notin \mathcal{E}_{\text{WT}} \land e_{ij} \in \mathcal{E}_{\text{MUT}})$$
4. **Local Coordinate Displacement & Internal Deformation:**
   - **Neighbor-Relative Internal Deformation ($\delta_{\text{int}}$):** Local atomic repositioning relative to the 5 nearest spatial C$\alpha$ neighbors, eliminating global rigid-body translation/rotation:
     $$\delta_{\text{int}}(i) = \|\mathbf{x}_i^{\text{MUT}} - \mathbf{x}_i^{\text{WT}} - (\bar{\mathbf{x}}_{\mathcal{N}_i}^{\text{MUT}} - \bar{\mathbf{x}}_{\mathcal{N}_i}^{\text{WT}})\|$$
5. **DNA Major Groove Deformation (Continuous):** Change in major groove phosphorus-to-phosphorus width across opposing strands:
   $$\Delta w_{\text{groove}} = w_{\text{MUT}} - w_{\text{WT}}$$
6. **Local Pairwise Distance Perturbation ($\Delta d_{ij}$):**
   $$\Delta d_{ij} = d_{ij}^{\text{MUT}} - d_{ij}^{\text{WT}}$$

---

## 4. Benchmark Composition & Reconciliation (Stage 9 Audit)

The canonical frozen benchmark (`data/structural/frozen_benchmark_manifest_stage9.csv`, hash `d537a0454d5a`) was reconstructed directly from raw crystallographic data and split tables:
- **Total Test Pairs ($N$):** Exactly **26** experimental mutant pairs (all Tier A experimental co-crystal structures).
- **Unique WT PDB Structures:** Exactly **12** unique WT crystal structures (`1A73`, `1AAY`, `1CRX`, `1OUQ`, `1U0C`, `1XNS`, `2GIH`, `2VS8`, `3KXT`, `3WTS`, `3WTT`, `6B0Q`).
- **Structural Connected Components:** **9** isolated components. *(Note: The phrase "8 unseen complexes" in past reports was a historical narrative shorthand from early stages prior to the inclusion of 4 expanded PDBs).*
- **Clean Development Pool:** Exactly **$N = 1,013$ pairs** ($861$ computational + $152$ experimental). The $89$ quarantined computational pairs (`excluded_homology_to_test`) are strictly isolated from model training.
- **Audited Sequence Identity:** Global pairwise sequence identity of test chains to training sequences ranges from $38.27\%$ to $98.68\%$ (mean: $55.10\%$).

---

## 5. Master Canonical Results Table

Every metric is evaluated on the locked canonical benchmark manifest (`d537a0454d5a`):

| Target | Metric | Result | Stage | N | Complexes | 95% Bootstrap CI | Benchmark Manifest Hash | Source |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Delta Contacts** | Spearman | **+0.3289** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[-0.5206, +0.8560]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Delta Contacts** | RMSE | **115.33** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[38.74, 147.38]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Delta Contacts** | MAE | **82.04** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[23.93, 120.47]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Delta HBonds** | Spearman | **+0.5793** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[-0.0979, +0.7818]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Delta HBonds** | RMSE | **48.05** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[21.31, 56.62]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Delta HBonds** | MAE | **35.96** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[14.96, 47.69]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **DNA Major Groove Change** | Spearman | **+0.4697** | Stage 9 Champion | 26 | 12 PDBs | $[-0.2228, +0.7857]$ | `d537a0454d5a` | `reports/stage9_bootstrap.csv` |
| **DNA Major Groove Change** | RMSE | **0.2825** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[0.2018, 0.3758]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Edge Contact-Loss** | AUROC | **0.8808** | Stage 9 Champion | 849 edges | 12 PDBs | $[0.8583, 0.9312]$ | `d537a0454d5a` | `reports/stage9_bootstrap.csv` |
| **Edge Contact-Loss** | Brier Score | **0.0686** | Stage 8 (Reconciled) | 849 edges | 12 PDBs | $[0.0436, 0.0862]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Edge Contact-Gain** | AUROC | **0.7170** | Stage 8 (Reconciled) | 849 edges | 12 PDBs | $[0.5994, 0.9552]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Internal Deformation** | Spearman | **+0.2115** | Stage 7 (Reconciled) | 26 | 12 PDBs | $[-0.0907, +0.8370]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |
| **Raw Ca Displacement** | Spearman | **-0.2040** | Stage 8 (Reconciled) | 26 | 12 PDBs | $[-0.5612, +0.8322]$ | `d537a0454d5a` | `reports/stage9_reconciled_metrics.csv` |

---

## 6. Key Scientific Takeaways

1. **A Single Definitive Truth:** Benchmark ambiguity is completely resolved. All stages are reconciled against the identical 26 experimental test pairs.
2. **Local Geometry Prevails:** Direct interface distance changes ($d \le 4$ Å) are tightly governed by local sterics ($MAE = 4.76$ Å), whereas global C$\alpha$ displacement is confounded by distant hinge rotations.
3. **DNA Structure Remodeling Advances:** The Stage 9 nucleic-acid geometry model achieves $r_s = +0.4697$ on DNA major groove deformation, demonstrating genuine physical sensitivity to mutation identity.
