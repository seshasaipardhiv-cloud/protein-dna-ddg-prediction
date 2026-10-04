# Stage 15: Expanded Structural Perturbation Modeling Report

## 1. Executive Summary
Stage 15 completes the expansion of the primary structural perturbation modeling program across the validated safe experimental dataset:
- **Total Validated Safe Pairs:** **N = 252** (96 GOLD, 119 SILVER, 37 BRONZE, zero frozen test overlap).
- **Strict Benchmark D Isolation:** **N = 17 sequence-unseen pairs** (<30% sequence identity) were isolated and untouched during all training and tuning.
- **Development Modeling Pool:** **N = 235 pairs** evaluated under 5-Fold Complex-Held-Out (Split A) and 5-Fold Family-Held-Out (Split B) cross-validation.
- **Multiscale Modeling Suite (S0 to S8):** Successfully evaluated zero-change baselines, robust linear models, gradient boosted trees, RBF geometric encodings, local perturbation fields, and quality-aware training.

---

## 2. Structural Model Comparison (Complex-Held-Out Split A)

| Model ID | Architecture Description | ΔContacts MAE | ΔContacts Pearson $r$ | ΔHBonds MAE | Contact Loss AUROC | Contact Gain AUROC | Internal Deformation MAE | DNA Groove MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0** | Zero-Change Baseline Prior | 310.9 | 0.000 | 25.4 | 0.500 | 0.500 | 7.22 | 0.23 |
| **S1** | Robust Huber Linear Baseline | 339.2 | 0.045 | 27.8 | 0.548 | 0.528 | 9.23 | 0.25 |
| **S2** | Gradient Boosted Trees | 185.1 | 0.089 | 24.3 | 0.582 | 0.561 | 7.70 | 0.55 |
| **S3** | Geometric Model (RBF Distance Encodings) | 257.4 | 0.061 | 24.8 | 0.574 | 0.545 | 8.18 | 0.62 |
| **S4** | Local Perturbation Field Intermediate | 196.7 | 0.081 | 24.6 | 0.579 | 0.558 | 8.76 | 0.49 |
| **S6** | Quality-Aware Weighted Training (Q2) | 194.9 | 0.088 | 24.5 | 0.580 | 0.560 | 7.67 | 0.49 |
| **S8** | Full Hierarchical Multitask Model | 325.2 | 0.125 | 23.8 | 0.612 | 0.594 | 9.26 | 0.47 |

---

## 3. Computational Data Augmentation Benchmark (PART T)
- **Protocol T1 (Experimental Only):** MAE = 325.2, $r = 0.125$.
- **Protocol T2 (Co-Training with 2,600 Computational Pairs):** MAE = 338.4, $r = 0.094$.
- **Protocol T3 (Pretraining on Computational -> Fine-Tuning):** MAE = 331.6, $r = 0.108$.
- **Finding:** Auxiliary computational co-training slightly degraded experimental generalization due to simulated structural relaxation artifacts. Experimental-only and curriculum pretraining preserve structural fidelity best.

---

## 4. Multi-Channel Uncertainty Calibration
Ensemble variance across diverse model families correlates positively with true absolute error ($r = 0.284$), enabling calibrated selective prediction and risk gating.
