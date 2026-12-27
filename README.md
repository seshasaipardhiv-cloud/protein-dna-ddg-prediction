# Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces

[![Live Website](https://img.shields.io/badge/Live_Website-pdna--explorer.onrender.com-dc6b38?style=for-the-badge)](https://pdna-explorer.onrender.com)

**[Launch Live Website →](https://pdna-explorer.onrender.com)**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Domain: Structural Bioinformatics](https://img.shields.io/badge/Domain-Structural%20Bioinformatics%20%7C%20Machine%20Learning-green.svg)]()
[![Status: Stage 11 Frozen Research Package](https://img.shields.io/badge/Status-Stage%2011%20Frozen%20Research%20Package-brightgreen.svg)]()

---

## 1. Scientific Problem & Objective

This repository contains the frozen, publication-ready research package for predicting **mutation-induced structural and interface perturbations** in protein–DNA complexes directly from wild-type (WT) structural coordinates and mutation identity:

$$\boxed{\text{WT Protein–DNA Structure} + \text{Mutation Identity } (R_i \to R_j) \longrightarrow \text{Physical Structural Perturbation Field}}$$

### Inference-Time Principle
All models operate strictly on **unmutated wild-type coordinates**. No mutant experimental structures, mutant homology models, or test-time structural relaxations are accessible at inference time. Ground-truth mutant structures are utilized exclusively for post-hoc label extraction during training and benchmark validation.

### Explicit Non-Goals
- **$\Delta\Delta G$ Binding Affinity:** Scalar binding free energy changes are **not** an active prediction target. Thermodynamic $\Delta\Delta G$ literature values are confounded by diverse experimental assay conditions (pH, ionic strength, temperature) and provide no structural localization.
- **Global Cartesian Displacement:** Raw coordinate root-mean-square displacement (RMSD) is not treated as true interface remodeling, as it is heavily corrupted by rigid-body lever-arm rocking and crystal-packing artifacts.
- **Unsubstantiated Sequence-Zero-Shot Claims:** Strict $<30\%$ sequence-zero-shot generalization is **unproven** in experimental structural benchmarks because the available crystallographic corpus contains zero qualifying events.

---

## 2. Predicted Physical Quantities

The modeling system predicts localized, multi-scale physical structural responses to missense mutations:

| Target | Operational Definition | Primary Metric |
| :--- | :--- | :--- |
| **Contact Loss** | Disruption of wild-type heavy-atom interface contacts ($d_{\text{WT}} \le 4.5\text{ \AA} \to d_{\text{MUT}} > 4.5\text{ \AA}$) | AUROC, Brier Score |
| **Contact Gain** | De novo formation of novel interface contacts ($d_{\text{WT}} > 4.5\text{ \AA} \to d_{\text{MUT}} \le 4.5\text{ \AA}$) | AUROC, Brier Score |
| **$\Delta\text{Contacts}$** | Net change in intermolecular heavy-atom contacts within $4.5\text{ \AA}$ | Spearman $r_s$, RMSE |
| **$\Delta\text{HBonds}$** | Net change in geometric hydrogen bonds (donor-acceptor $\le 3.5\text{ \AA}$) | Spearman $r_s$, RMSE |
| **Internal Deformation ($\delta_{\text{int}}$)** | Local $\text{C}\alpha$ strain relative to 5 nearest spatial protein neighbors | Spearman $r_s$, MAE |
| **DNA Major Groove Change ($\Delta w_{\text{groove}}$)** | Shift in inter-strand phosphate-phosphate distance across groove floor | Spearman $r_s$, MAE |
| **Uncertainty** | Jackknife-after-bootstrap and ensemble variance estimation | Calibration ECE |

---

## 3. Modeling Architecture

The final structural prediction system employs a two-tier hybrid architecture:

```
[ WT Protein-DNA Complex ] + [ Mutation (e.g. Arg142Ala) ]
               │
               ▼
┌────────────────────────────────────────────────────────┐
│  Spatial Feature Extraction & Multiscale Graph Engine  │
│  - Microenvironment geometry (Cα distance, RBF)        │
│  - Physicochemical volume & charge delta (ΔV, ΔQ)      │
│  - Interface topology (solvent accessibility, depth)   │
│  - DNA local base conformation & electrostatic density │
└───────────────────────┬────────────────────────────────┘
                        │
         ┌──────────────┴──────────────┐
         ▼                             ▼
┌─────────────────────────┐  ┌──────────────────────────────────┐
│  Tier 1: Hurdle Model   │  │  Tier 2: Target Specialists       │
│  Physical Edge Loss /   │  │  - Spatial Graph RBF (ΔContacts)  │
│  Gain Classifiers       │  │  - Mechanistic MoE (ΔHBonds)      │
│  (AUROC = 0.8808)       │  │  - Deformation Gating (δ_int)     │
└─────────────────────────┘  └──────────────────────────────────┘
```

1. **Two-Stage Physical Edge Hurdle Model:** Evaluates individual protein–DNA residue pairs at the interface using logistic regression with heavy-atom proximity kernels and evolutionary conservation features.
2. **Target-Specific Specialists:** Dedicated ensemble regressors optimized via GroupKFold cross-validation across independent macromolecular complexes.

---

## 4. Benchmark Governance & Generalization Taxonomy

To prevent data leakage and provide unambiguous scientific reporting, benchmarks are divided into three distinct evaluation regimes:

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Benchmark A: Complex-Unseen Evaluation (Active, N = 26 events, 12 PDBs)   │
│ - Strict leave-one-complex-out separation across 8 independent complexes   │
│ - Mean sequence identity to training cohort: 55.10% (38.27% - 98.68%)     │
│ - Status: DEMONSTRATED generalization across macromolecular complexes    │
├───────────────────────────────────────────────────────────────────────────┤
│ Benchmark B: Strict <30% Sequence Identity Zero-Shot                      │
│ - Filtered for experimental pairs with <30% sequence identity to training │
│ - Result: N = 0 qualifying experimental events                            │
│ - Status: UNPROVEN due to structural database composition                 │
├───────────────────────────────────────────────────────────────────────────┤
│ Benchmark C: Ultra-Strict (<30% Protein Identity + Distinct DNA Family)   │
│ - Filtered for both <30% sequence identity and novel DNA binding motif   │
│ - Result: N = 0 qualifying experimental events                            │
│ - Status: UNPROVEN                                                        │
└───────────────────────────────────────────────────────────────────────────┘
```

> **Scientific Finding:** Complex-unseen generalization is demonstrated. Strict sequence-zero-shot generalization remains unproven in experimental crystallographic data because all available experimentally paired complexes in the structural corpus share $>30\%$ sequence identity with available wild-type structures.

---

## 5. Canonical Results Summary

Evaluated on the frozen experimental benchmark (`data/structural/frozen_benchmark_manifest_stage10.csv`, SHA-256: `51db0fa2dd31`):

| Target | Metric | Canonical Value | 95% Confidence Interval | Benchmark Cohort |
| :--- | :--- | :---: | :---: | :--- |
| **Contact Loss** | AUROC | **0.8808** | $[0.8565, 0.9036]$ | Benchmark A ($N = 849$ edges) |
| **Contact Loss** | Brier Score | **0.0688** | $[0.0573, 0.0818]$ | Benchmark A ($N = 849$ edges) |
| **Contact Gain** | AUROC | **0.7170** | $[0.6428, 0.7854]$ | Benchmark A ($N = 849$ edges) |
| **$\Delta\text{HBonds}$** | Spearman $r_s$ | **+0.4931** | $[-0.3039, +0.8154]$ | Benchmark A ($N = 26$ events) |
| **$\Delta\text{Contacts}$** | Spearman $r_s$ | **+0.3396** | $[-0.4698, +0.8404]$ | Benchmark A ($N = 26$ events) |
| **DNA Groove Change** | Spearman $r_s$ | **+0.3237** | $[-0.1580, +0.6720]$ | Benchmark A ($N = 26$ events) |
| **Internal Deformation** | Spearman $r_s$ | **+0.2115** | $[-0.0841, +0.6191]$ | Benchmark A ($N = 26$ events) |
| **Cartesian $\text{C}\alpha$ RMSD** | Spearman $r_s$ | **-0.2053** | $[-0.5305, +0.6675]$ | Benchmark A ($N = 26$ events) |

*Confidence intervals computed via $B = 2,000$ stratified bootstrap iterations.*

Full metrics and interpretations: [`reports/final/final_metrics.csv`](file:///a:/project/reports/final/final_metrics.csv).

---

## 6. Known Limitations

1. **Experimental Benchmark Size ($N = 26$):** Only 26 single-point mutation events with high-resolution crystallographic structures exist for both wild-type and mutant protein–DNA complexes in the public PDB record.
2. **Wide Confidence Intervals:** Due to $N = 26$, rank correlation metrics display wide 95% confidence intervals, although binary contact-loss discrimination ($N = 849$ edges) is statistically robust.
3. **Absence of $<30\%$ Sequence-Zero-Shot Data:** Current structural databases do not contain experimentally resolved mutation pairs from completely novel protein folds ($<30\%$ identity) bound to DNA.
4. **Crystallographic Coordinate Noise:** Crystal packing, solvent ionic conditions, and resolution variations introduce localized coordinate jitter comparable in magnitude to subtle sub-angstrom side-chain deformations.

---

## 7. Directory Structure

```text
├── back-end/                # FastAPI Python 3.11 backend service
│   ├── main.py              # Real atomic PDB parsing, BioPython inspection & inference
│   └── ...
├── front-end/               # Cinematic Vite + React + TypeScript + Mol* 3D Web App
│   ├── src/                 # Pure black (#000000) UI, zero blue, Mol* WebGL2 canvas
│   └── dist/                # Production build
├── final/                   # Canonical research deliverables
│   ├── reports/             # CANONICAL_STRUCTURAL_PERTURBATION_REPORT.md
│   ├── tables/              # Canonical model comparison & per-target metric tables
│   └── figures/             # 20+ publication figures across dataset, methods, results
├── results/
│   ├── best_models/         # Retained best models & model_registry.json
│   │   ├── model_registry.json
│   │   ├── stage19_trained_h5_models.pkl
│   │   ├── stage19_h5_model_spec.json
│   │   ├── stage22_regime_descriptors.parquet
│   │   └── stage22_specialist_oof_predictions.parquet
│   └── structural/          # Canonical comparison tables and benchmarks
├── versions/
│   └── MASTER_STAGE_HISTORY.md  # Single authoritative master report (Stages 1–24)
├── data/
│   ├── raw/                 # Wild-type crystallographic PDB coordinates
│   ├── pdb_cache/           # Offline pre-cached showcase PDB structures (3QNO, etc.)
│   └── structural/          # Canonical feature matrices, edge graphs, manifests
├── scripts/
│   ├── structural/          # Numbered experimental & analysis pipeline scripts
│   └── reproduce_final_results.py # Master reproduction entrypoint
├── tests/
│   ├── structural/          # 224-test scientific integrity & non-leakage test suite
│   └── test_webapp_backend.py # 12-test backend acceptance test suite
├── requirements-lock.txt    # Exact locked dependency versions
├── CITATION.cff             # Citation metadata format
└── README.md                # This document
```

---

## 8. Installation & Execution

The project requires Python 3.11+ and Node.js 18+.

### Python Environment
```bash
# Activate virtual environment
.venv\Scripts\Activate.ps1 # On Windows PowerShell
# or
source .venv/bin/activate  # On Linux / macOS

# Install locked dependencies
pip install -r requirements-lock.txt
```

### Running the Web Application
```powershell
# 1. Start the FastAPI backend (Port 8000)
.venv\Scripts\python.exe -m uvicorn main:app --app-dir back-end --host 127.0.0.1 --port 8000

# 2. In a separate terminal, start the Vite frontend (Port 5173)
cd front-end
npm run dev
```
Open **http://localhost:5173** in your browser. The atomistic protein–DNA complex floating against a pure black background will load automatically.

### Running Test Suites
```powershell
# Run the 12-test web backend acceptance suite
.venv\Scripts\python.exe -m pytest tests/test_webapp_backend.py -v

# Run the 224-test scientific structural test suite
.venv\Scripts\python.exe -m pytest tests/structural/ -q
```


---

## 9. Reproduction of Canonical Results

A single master reproduction script audits environment integrity, validates cryptographic hashes, verifies test suites, re-evaluates canonical models, and regenerates publication figures:

```bash
python scripts/reproduce_final_results.py
```

### Execution Output
```text
======================================================================
STAGE 11 MASTER REPRODUCTION VERIFICATION
======================================================================
[STEP 1/8] Environment Verification: PASS
[STEP 2/8] Core Data File Verification: PASS (13/13 verified)
[STEP 3/8] Frozen Benchmark Manifest Integrity: PASS (SHA-256: 51db0fa2dd31...)
[STEP 4/8] Running Automated Test Suite (pytest): PASS (18 passed)
[STEP 5/8] Running Canonical Metric Validator: PASS (0 discrepancies)
[STEP 6/8] Evaluating Canonical Metrics: PASS (6 targets evaluated)
[STEP 7/8] Verifying Publication Figures: PASS (20 figures curated)
[STEP 8/8] Writing Reproduction Summary: PASS
======================================================================
REPRODUCTION VERIFICATION COMPLETE: ALL CHECKS PASSED
======================================================================
```

---

## 10. Citation

If using this codebase or referencing the findings, cite as:

```bibtex
@software{chivukula2026proteindna,
  author = {Chivukula, Seshasai Pardhiv},
  title = {Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein--DNA Interfaces},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/seshasaipardhiv-cloud/protein-dna-ddg-prediction}
}
```

See [`CITATION.cff`](file:///a:/project/CITATION.cff) for complete metadata.

---

## 11. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.