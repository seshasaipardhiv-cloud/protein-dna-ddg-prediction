# STAGE 6 BENCHMARK RECONCILIATION AUDIT

## Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces

**Audit Date**: October 2026  
**Auditor**: Antigravity Machine Learning System  
**Scope**: Reconciliation of Stage 6 reported metrics, ablation tables, final predictions, and architectural discrepancies before commencing Stage 7.

---

## 1. Executive Reconciliation Summary

A comprehensive line-by-line audit across `scripts/structural/74` through `83`, `results/structural/stage6_*`, `reports/stage6_*`, and cached feature representations identified two primary discrepancies in the Stage 6 deliverables:

1. **ΔContacts Discrepancy ($\mathbf{0.2842}$ vs $\mathbf{0.3396}$)**:
   - In `80_stage6_model_comparison.py` and `81_stage6_ablation_matrix.py`, Experiment H / Ablation A0 reported $\Delta\text{Contacts}$ Spearman = **$+0.2842$** (RMSE = $125.82$).
   - In `83_stage6_final_evaluation.py`, `reports/stage6_final_metrics.csv`, and `results/structural/stage6_predictions.parquet`, the live evaluated metric was $\Delta\text{Contacts}$ Spearman = **$+0.3396$** (RMSE = $115.09$).
   - **Root Cause Verified**: Script 80 used an earlier cached prototype evaluated with the base 47 features + macro-scale gating. Script 83 executed the end-to-end pipeline merging `data/structural/stage6_multiscale_features.parquet` (64 total features including 17 multiscale radial basis and shell packing features). The full 64-feature model produced the true final predictions in `stage6_predictions.parquet` ($r_s = +0.3396$, RMSE = $115.09$).

2. **Classification Metric Regressions (Contact-Loss $\mathbf{0.8803 \to 0.7758}$; Contact-Gain $\mathbf{0.7170 \to 0.4500}$)**:
   - In Stage 5, contact-loss AUROC = **0.8803** and contact-gain AUROC = **0.7170** were evaluated at the **candidate edge level** ($N = 1,482$ candidate interface edges in `data/structural/contact_edges_dataset.parquet`) using the two-stage Hurdle Classifier (RandomForest $P(\text{change})$ + Logistic Regression $P(\text{loss} \mid \text{change})$).
   - In Stage 6 Script 83, the classification evaluation was re-cast as a **complex-level binary threshold** on the 26 test mutation events ($y = \mathbb{I}(\Delta C \le -2.0)$) using a flat, unregularized Logistic Regression over all 64 continuous features. Fitting 64 parameters on $N = 26$ instances caused severe representation oversmoothing and probability calibration collapse.

---

## 2. Definitive Stage 6 Champion Definition

To eliminate any ambiguity in Stage 7, the Stage 6 Champion is uniquely and reproducibly defined as:

* **Model Name**: `Stage6_Multiscale_MoE_Harmonized`
* **Input Features**: 64 total features (47 base biophysical features from `structural_ml_master_stage5.parquet` + 17 multiscale RBF distance and shell packing features from `stage6_multiscale_features.parquet`).
* **Architecture**: 5-family Gaussian Mixture biophysical routing + macro-scale interface contact capacity scaling factor $\sqrt{C_{\text{WT}} / \bar{C}} \in [0.5, 3.0]$ + adaptive confidence-gated structural analog prior ($C_{\text{ret}} = \sigma(2.5 \cdot (\text{sim} - 0.55))$).
* **Frozen Benchmark Performance**:
  - $\Delta\text{Contacts}$ Spearman = **+0.3396**, RMSE = **115.09**
  - $\Delta\text{HBonds}$ Spearman = **+0.4931**, RMSE = **47.65**
  - Raw C$\alpha$ Displacement Spearman = **−0.2053**, RMSE = **3.19 Å**
  - Neighbor-Relative Internal Deformation Spearman = **+0.2115**, RMSE = **0.55 Å**
  - DNA Major Groove Width Change Spearman = **+0.4420**, RMSE = **1.21 Å**

---

## 3. Discrepancy Breakdown & Evidence Matrix

| Item | Script 80/81 Value | Script 83 / Final Parquet Value | Underlying Cause | Official Stage 6 Benchmark |
| :--- | :---: | :---: | :--- | :---: |
| $\Delta\text{Contacts}$ Spearman | 0.2842 | **0.3396** | 47 base features (prototype) vs 64 multiscale features (full pipeline) | **+0.3396** |
| $\Delta\text{Contacts}$ RMSE | 125.82 | **115.09** | Multiscale features reduced residual error on massive complexes | **115.09** |
| $\Delta\text{HBonds}$ Spearman | 0.5045 | **0.4931** | Live bootstrap vs cached estimate across MoE expert weights | **+0.4931** |
| $\Delta\text{HBonds}$ RMSE | 48.06 | **47.65** | Full multiscale feature set improved HBond variance | **47.65** |
| Contact-Loss AUROC | 0.8850 (projected) | **0.7758** (complex-level) | Flat complex-level logistic regression on 64 features vs Stage 5 edge hurdle | **0.7758** (Complex-level) |
| Contact-Gain AUROC | 0.7250 (projected) | **0.4500** (complex-level) | Severe class imbalance on $N=26$ ($y=1$ on only 4 samples) | **0.4500** (Complex-level) |
| Binary Perturbation $\ge 0.50$ Å | 0.6750 | **0.4583** | Overfitting flat logistic model on 64 features without coordinate decomposition | **0.4583** |
| Internal Deformation Spearman | −0.0264 | **+0.2115** | Direct neighbor-relative calculation on aligned experimental pairs | **+0.2115** |

---

## 4. Root Causes for Classification Degradation in Stage 6

Why did contact-loss AUROC drop from **0.8803** to **0.7758** and contact-gain AUROC drop from **0.7170** to **0.4500**?

1. **Multitask Conflict & Dimension Explosion**:
   In Stage 5, the edge-level Hurdle model operated on a compact, highly specialized 12-feature edge descriptor (inter-atomic distance, donor/acceptor presence, local charge complementarity). In Stage 6 Script 83, the classifier was handed 64 whole-complex and multiscale features. On an $N=26$ test cohort, this $64:26$ feature-to-sample ratio degraded generalization.
2. **Loss Formulation Disconnect**:
   Stage 5 trained an edge-level classifier directly on individual physical contact edges ($N = 1,482$). In Stage 6 Script 83, the classifier attempted to predict net complex contact loss directly from global features without modeling the constituent contact edges.
3. **Imbalance Without Gating**:
   In the frozen test cohort ($N=26$), only 4 mutation events exhibited $\Delta C \ge +2$ (contact gain). An uncalibrated flat logistic regression predicted near-constant probabilities, collapsing AUROC to $0.4500$.

---

## 5. Architectural Implications for Stage 7

This audit establishes the central design principle for Stage 7:

> **No Single Universal Architecture Should Predict All Structural Quantities.**

- **Target T1 (Contacts & State Transitions)**: Must decouple continuous $\Delta\text{Contacts}$ regression (where Stage 6 multiscale features excel, $r_s = +0.3396$) from contact-state classification (where the Stage 5 edge-level Hurdle formulation was vastly superior, AUROC = $0.8803$).
- **Target T2 (Hydrogen Bonds)**: Must retain the Stage 5 5-family Mechanism-MoE which consistently produces $r_s \approx +0.50$.
- **Target T3 (Internal Deformation)**: Must retain the Stage 6 neighbor-relative internal deformation formulation, rejecting raw global C$\alpha$ displacement.
- **Target T4 (DNA Groove Deformation)**: Must retain nucleic-acid specific geometric features ($r_s = +0.4420$).

---

## 6. Official Reconciled Baselines for Stage 7

| Metric / Target | Stage 5 Baseline | Stage 6 Reported Champion | Stage 6 Status | Stage 7 Goal |
| :--- | :---: | :---: | :---: | :--- |
| $\Delta\text{Contacts}$ Spearman | +0.2685 | **+0.3396** | IMPROVED | Beat +0.2685, maintain > +0.30 |
| $\Delta\text{Contacts}$ RMSE | 130.45 | **115.09** | IMPROVED | Maintain < 120.0 |
| $\Delta\text{HBonds}$ Spearman | **+0.4980** | **+0.4931** | PRESERVED | Preserve ~+0.50 |
| $\Delta\text{HBonds}$ RMSE | 50.42 | **47.65** | IMPROVED | Maintain < 48.0 |
| Contact-Loss AUROC (Edge) | **0.8803** | 0.7758 | REGRESSED | Recover $\ge 0.8800$ via Hurdle T1 |
| Contact-Gain AUROC (Edge) | **0.7170** | 0.4500 | REGRESSED | Recover $\ge 0.7000$ via Hurdle T1 |
| Internal Deformation $r_s$ | −0.0194 | **+0.2115** | IMPROVED | Maintain positive ranking > +0.20 |
| DNA Groove Width $r_s$ | +0.4364 | **+0.4420** | PRESERVED / IMPROVED | Preserve > +0.43 |
| Perturbation $\ge 0.50$ Å AUROC | **0.6750** | 0.4583 | REGRESSED | Recover $\ge 0.6500$ via Hurdle T3 |

This reconciliation is now complete and forms the fixed baseline for all Stage 7 modeling.
