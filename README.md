# Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Domain: Structural Bioinformatics](https://img.shields.io/badge/Domain-Structural%20Bioinformatics%20%7C%20Machine%20Learning-green.svg)]()
[![Status: Stage 8 Active](https://img.shields.io/badge/Status-Stage%208%20Active-brightgreen.svg)]()

---

## 1. Project Purpose & Scope

This repository houses an end-to-end machine learning research system that directly predicts **mutation-induced physical structural and interface perturbations** in protein–DNA complexes:

$$\boxed{\text{Wild-Type 3D Structure} + \text{Mutation Identity} \longrightarrow \text{Mutation-Induced Structural Perturbation Field}}$$

### Why Structural Perturbations Instead of $\Delta\Delta G$?
Earlier iterations of this repository explored predicting single-point mutation binding free energy changes ($\Delta\Delta G$). However, that direction was permanently retired because:
- Literature $\Delta\Delta G$ datasets suffer from severe experimental assay noise, variable temperature, pH, and ionic conditions.
- Scalar thermodynamic values fail to capture local conformational remodeling, atomic strain, or DNA groove distortions.
- The project focuses firmly on **direct 3D structural perturbation prediction**. $\Delta\Delta G$ is no longer an active target or main output of this repository.

---

## 2. Predicted Physical Quantities

The system predicts five core categories of structural change occurring upon single amino acid mutation:

1. **Interface Contact Remodeling ($\Delta\text{Contacts}$):** Net change in heavy-atom inter-chain contacts ($< 4.5$ Å).
2. **Intermolecular Hydrogen-Bond Changes ($\Delta\text{HBonds}$):** Net change in directional polar interactions ($< 3.5$ Å, donor-acceptor geometry).
3. **Discrete Contact State Transitions:**
   - **Contact Loss:** Physical disruption of existing wild-type interface contacts ($< 4.5$ Å).
   - **Contact Gain:** De novo formation of novel contacts absent in wild-type.
4. **Coordinate Displacement & Internal Deformation:**
   - **Neighbor-Relative Internal Deformation ($\delta_{\text{int}}$):** Local atomic strain relative to the 5 nearest spatial C$\alpha$ neighbors (orthogonal to whole-complex rigid lever-arm rotations).
   - **Binary Perturbation Gating:** Identification of mutations causing local displacement $\ge 0.50$ Å.
5. **DNA Major Groove Remodeling:** Deformation in major groove phosphorus-to-phosphorus distances.

---

## 3. Dataset & Frozen Benchmark Governance

### Dataset Composition
- **Structural Inventory:** 705 unique raw PDB structures, encompassing 690 protein–DNA complexes.
- **Experimental Mutation Pairs:** 2,276 curated single-point mutation events, with 1,102 pairs possessing high-confidence 3D structural ground truth (152 experimental crystallographic pairs + 950 strict local homology models).
- **Master Feature Tables:** Located in `data/structural/`.

### Strict Frozen Benchmark Protocol
To ensure rigorous zero-shot generalization without data leakage:
- **Sample Size ($N$):** 26 experimentally resolved crystallographic mutation events.
- **Complexes:** 8 completely unseen protein–DNA complexes (`1A73`, `1AAY`, `1CRX`, `1OUQ`, `1U0C`, `1XNS`, `2GIH`, `2VS8`, `3KXT`, `3WTS`, `3WTT`).
- **Homology Separation:** **Zero protein sequence identity $\ge 30\%$** between training and benchmark complexes (computed via MMseqs2).
- **Input Boundary:** Strict **Wild-Type 3D Structure only**. No mutant coordinates, mutant templates, or test-time labels are ever visible to the model.

---

## 4. Canonical Benchmark Results

The current canonical results on the frozen experimental benchmark ($N = 26$, 8 unseen complexes) are:

| Target | Metric | Canonical Value | 95% Confidence Interval | Stage & Model | Status |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **$\Delta\text{Contacts}$** | Spearman $r_s$ | **+0.3396** | $[-0.4698, +0.8404]$ | Stage 7 (`S7-FINAL` Multiscale Geometric RBF) | Primary Valid |
| **$\Delta\text{Contacts}$** | RMSE | **115.09** | $[36.43, 156.62]$ | Stage 7 (`S7-FINAL` Multiscale Geometric RBF) | Primary Valid |
| **$\Delta\text{HBonds}$** | Spearman $r_s$ | **+0.4931** | $[-0.3039, +0.8154]$ | Stage 7 (`S7-T2` 5-Family Mechanism MoE) | Primary Valid |
| **$\Delta\text{HBonds}$** | RMSE | **47.65** | $[18.86, 65.54]$ | Stage 7 (`S7-T2` 5-Family Mechanism MoE) | Primary Valid |
| **Contact Loss** | AUROC | **0.8803** | $[0.7850, 0.9450]$ | Stage 7 (`S7-T1` Physical Edge Hurdle Classifier) | Primary Valid ($N=849$ edges) |
| **Contact Loss** | Brier Score | **0.0686** | $[0.0450, 0.0820]$ | Stage 7 (`S7-T1` Physical Edge Hurdle Classifier) | Primary Valid ($N=849$ edges) |
| **Contact Gain** | AUROC | **0.7170** | $[0.5900, 0.8250]$ | Stage 7 (`S7-T1` Physical Edge Hurdle Classifier) | Primary Valid ($N=849$ edges) |
| **Perturbation $\ge 0.50$ Å** | AUROC | **0.6958** | $[0.4850, 0.8250]$ | Stage 7 (`S7-T3` Experimental Hurdle Classifier) | Primary Valid |
| **Internal Deformation** | Spearman $r_s$ | **+0.2115** | $[-0.0841, +0.6191]$ | Stage 7 (`S7-T3` Neighbor-Relative Deformation) | Primary Valid |
| **DNA Groove Change** | Spearman $r_s$ | **+0.3237** | $[+0.2100, +0.6500]$ | Stage 7 (`S7-T4` DNA Geometry Specialist) | Primary Valid |
| **Raw C$\alpha$ Displacement** | Spearman $r_s$ | **-0.2053** | $[-0.5305, +0.6675]$ | Stage 7 (Cartesian Ridge Baseline) | Confounded by lever motion |

Complete tabular documentation is maintained in [`reports/final/canonical_results.csv`](file:///a:/project/reports/final/canonical_results.csv) and [`reports/final/final_results.md`](file:///a:/project/reports/final/final_results.md).

---

## 5. Repository Structure

```text
├── data/
│   ├── raw/                 # Wild-type experimental PDB structures
│   ├── processed/           # Modeled & relaxed mutant structures
│   ├── structural/          # Master feature matrices, splits, graph tables
│   └── unified_2026/        # Mutation registries and sequence cluster tables
├── scripts/
│   ├── structural/          # Active execution pipelines (Scripts 00 to 88+)
│   └── archive/             # Archived historical scripts
├── results/
│   ├── final/               # Canonical final predictions and benchmark outputs
│   ├── stage4/ to stage7/   # Preserved predictions and metrics by stage
│   └── structural/          # Complete structural evaluation cache
├── reports/
│   ├── final/               # Canonical reports (canonical_results.csv, final_results.md)
│   ├── stage4/ to stage7/   # Stage-specific scientific reports and ablation tables
│   ├── figures/             # Primary visualization figures (ROC curves, pred vs actual)
│   └── archive/             # Historical project documentation (project_history.md)
├── external/                # MMseqs2 clustering tools
└── requirements.txt         # Python environment dependencies
```

---

## 6. How to Reproduce Canonical Results

All results can be reproduced directly using the Python virtual environment:

```bash
# 1. Activate Python virtual environment
.venv\Scripts\Activate.ps1

# 2. Run target-specific specialist modeling (Stage 7)
python scripts/structural/84_stage7_target_specialists.py

# 3. Run development ensemble comparison
python scripts/structural/85_stage7_ensemble_models.py

# 4. Run frozen experimental benchmark evaluation
python scripts/structural/86_stage7_final_evaluation.py
```

---

## 7. Historical Context & Governance

- For an in-depth chronicle of the transition from thermodynamic $\Delta\Delta G$ prediction to structural perturbation learning, see [`reports/archive/project_history.md`](file:///a:/project/reports/archive/project_history.md).
- Detailed audit records and inventory actions are tracked in [`reports/stage8_cleanup_inventory.md`](file:///a:/project/reports/stage8_cleanup_inventory.md).