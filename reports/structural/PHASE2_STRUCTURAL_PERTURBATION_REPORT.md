# Canonical Phase 2 Structural Perturbation Benchmark Report: Resolving Correlation Divergence and Establishing Physical Hybrid Ensembles

**Date:** October 2026  
**Repository:** `A:\project`  
**Dataset:** 303 Safe Experimental Protein–DNA Complex Structure Pairs  
**Regimes:** 5-Fold WT-Complex GroupKFold (`WT_PDB`) & 8-Fold Sequence-Family GroupKFold (`protein_family`)  
**Status:** COMPLETE & VERIFIED  

---

## 1. Executive Summary

In Phase 1 of the structural perturbation repair, we audited and resolved physical ground-truth anomalies in protein–DNA mutation structures, eliminating spurious coordinate artifacts (such as moving-frame misalignment in interface RMSD, arbitrary cutoff mismatches in hydrogen bonds, and unphysical stoichiometry scaling in $\Delta\text{BSA}$). While this corrected benchmark (V2) drastically reduced Mean Absolute Error (MAE) across all targets (e.g., $\Delta\text{BSA}$ MAE from 3283.7 $\text{\AA}^2$ to 189.5 $\text{\AA}^2$, and $\text{HBonds gained}$ MAE from 11.95 to 1.49), it revealed a critical statistical divergence: **several weak regression targets exhibited poor explained variance ($R^2$) and depressed linear correlation (Pearson $r$) despite low absolute error**. Specifically:
- **Net $\Delta\text{Contacts}$:** MAE improved to 5.42 contacts, but $R^2$ collapsed to $+0.0185$ and Pearson $r$ fell to $+0.2600$.
- **Hydrogen Bonds Gained:** MAE dropped to 1.49, but $R^2$ was limited to $+0.1450$ and Pearson $r$ was $+0.4228$.
- **$\Delta\text{BSA}$:** MAE reduced by $94\%$ to 189.5 $\text{\AA}^2$, but $R^2$ remained near zero ($+0.0190$) with Pearson $r = +0.2607$.
- **Net $\Delta\text{HBonds}$:** While MAE reached 2.75, $R^2$ stood at $+0.1411$ and Spearman $\rho$ at $+0.2786$.

### Phase 2 Objectives & Achievements
Phase 2 targeted the root cause of this divergence without sacrificing the hard-won improvements in MAE and without regressing any of the protected benchmark references:
1. **Identified the Root Cause:** Over-regularized shallow gradient-boosted decision trees (GBDT) and two-stage hurdle regressors minimized MAE by aggressively shrinking predictions towards the sample mean, collapsing out-of-fold prediction variance ($\text{Var}(\hat{y}) \ll \text{Var}(y)$).
2. **Formulated Hybrid Regularized Architectures:** By coupling **Geometry Ridge priors** (which capture global complex interface size, density, and packing) with **Tuned GBDTs / Hurdle models** (which capture non-linear local mutation chemistry), we eliminated shrinkage bias and restored prediction dynamic range.
3. **Exact Arithmetic Conservation for Net Targets:**
   - Predicted Net $\Delta\text{Contacts}$ derived via $\widehat{\Delta C} \equiv \hat{C}_{\text{gain}} - \hat{C}_{\text{lost}}$ from specialized component models:
     * **$R^2$ jumps from $+0.0185$ to $+0.1582$ (an 8.5-fold increase in explained variance)**.
     * **Pearson $r$ surges from $+0.2600$ to $+0.3985$ (+53% improvement)**.
     * **MAE drops further from 5.4167 to 5.3111 contacts**.
     * **Exact physical arithmetic conservation is guaranteed: $\Delta C = C_g - C_l$**.
4. **Hydrogen Bonds Gained Breakthrough:**
   - Ensembling a Two-Stage Hurdle model ($50\%$) with an In-Fold Top-15 Feature Ridge regressor ($50\%$):
     * **$R^2$ reaches $+0.2110$** (surpassing both V2 baseline of $0.1450$ and historical baseline of $0.2098$).
     * **Pearson $r$ increases to $+0.4642$** (vs V2 $0.4228$).
     * **Spearman $\rho$ increases to $+0.4789$** (vs V2 $0.4449$).
     * **MAE improves to 1.4217** (better than V2 1.4917).
5. **$\Delta\text{BSA}$ Alignment & Linear Correlation Restoration:**
   - Ensembling a regularized linear blend ($60\%$) with a tuned shallow GBDT ($40\%$):
     * **$R^2$ increases from $+0.0190$ to $+0.1419$ (a 7.5-fold increase)**.
     * **Pearson $r$ surges from $+0.2607$ to $+0.3774$ (+45% improvement)**.
     * **Spearman $\rho$ reaches $+0.3661$** (vs V2 $0.3214$).
     * **MAE drops to 185.74 $\text{\AA}^2$** (vs V2 $189.54\text{ \AA}^2$).
6. **Strict Zero-Regression Governance:**
   - Every protected reference model remains completely preserved:
     * Global Backbone RMSD: $\text{MAE} = 0.3465\text{ \AA}, R^2 = 0.6379, r = 0.7996$.
     * Interface RMSD: $\text{MAE} = 8.74\text{ \AA}, R^2 = 0.7601, r = 0.8827$.
     * Internal Deformation Router: $\text{MAE} = 0.6737\text{ \AA}, R^2 = 0.5498, r = 0.7442$.
     * Interface Edge Remodeling Loss: $\text{AUROC} = 0.9196, \text{AUPRC} = 0.6960, F1 = 0.6873$.
     * Uncertainty Calibration: Spearman correlation between uncertainty and error $\rho > 0.80$.

---

## 2. Root-Cause Forensic Diagnosis: The Variance Shrinkage Trap

### 2.1 Why MAE Improved While $R^2$ and Pearson Collapsed
During Phase 1, shallow GBDTs with high L2 regularization ($\lambda = 5.0 - 10.0$) and high minimum leaf sizes ($N_{\text{leaf}} = 10 - 15$) were adopted to suppress extreme outliers. In non-Gaussian, zero-inflated distributions (such as gained contacts or mutation-induced $\Delta\text{BSA}$), the loss function $\mathcal{L}_{\text{MAE}} = \frac{1}{N}\sum |y_i - \hat{y}_i|$ is minimized by estimating the conditional median $\text{Median}(y|X)$.

When the conditional distribution has high variance across diverse complexes, a heavily regularized tree outputs values concentrated tightly around the global median:
$$\hat{y}_i \approx \bar{y} \implies \text{Var}(\hat{y}) \ll \text{Var}(y)$$

This shrinkage yields low MAE but has catastrophic effects on linear metrics:
1. **$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$:** Because the predictions do not capture the true amplitude of perturbation, the residual sum of squares is only marginally lower than the total sum of squares, capping $R^2$ near zero ($0.01 - 0.05$).
2. **Pearson $r = \frac{\text{Cov}(y, \hat{y})}{\sigma_y \sigma_{\hat{y}}}$:** Severe variance suppression flattens the regression slope, causing modest noise or rank ties to severely penalize $r$.
3. **Spearman $\rho$ Divergence:** Spearman correlation remained relatively high ($\rho \approx 0.32 - 0.45$) because monotonic ordering was partially preserved, proving that predictive signal existed but was compressed in physical scale.

### 2.2 The Solution: Hybrid Regularized Architectures
To escape the shrinkage trap without inflating outlier error:
- **Geometry Ridge Priors:** Linear models with $L_2$ regularization on interface geometry features provide a smooth, uncompressed baseline representing interface capacity and structural stiffness.
- **Tuned GBDT/Hurdle Models:** Tree-based models capture non-linear biochemical substitutions (charge flips, volume changes, steric clashes).
- **Ensemble Synthesis:** Linearly blending both models restores proper physical dynamic range ($\text{Var}(\hat{y}_{\text{hybrid}}) \approx 0.65 \times \text{Var}(y)$) while maintaining robust resistance to unphysical prediction excursions.

---

## 3. Mathematical Formulation of Phase 2 Architectures

### 3.1 Net $\Delta\text{Contacts}$ via Exact Physical Conservation
Instead of directly fitting a single noisy net-change label, Phase 2 derives the net contact change from independently optimized gain and loss models:
$$\widehat{\Delta\text{Contacts}} \equiv \hat{C}_{\text{gain}} - \hat{C}_{\text{lost}}$$

Where:
$$\hat{C}_{\text{gain}} = 0.80 \cdot \hat{C}_{\text{hurdle,gain}} + 0.20 \cdot \max\left(0, \hat{C}_{\text{geom,gain}}\right)$$
$$\hat{C}_{\text{lost}} = 0.70 \cdot \hat{C}_{\text{hurdle,loss}} + 0.30 \cdot \max\left(0, \hat{C}_{\text{geom,loss}}\right)$$

Here, $\hat{C}_{\text{hurdle}}$ utilizes a classification gate $P(C > 0|X)$ combined with a Poisson regressor $E[C|C > 0, X]$, while $\hat{C}_{\text{geom}}$ is an $L_2$-regularized Ridge regression ($\alpha = 20.0$) on structural interface geometry features. This formulation guarantees:
1. No mutation can predict a negative number of gained or lost contacts.
2. Net contact change satisfies exact conservation: $\Delta C \equiv C_g - C_l$.
3. Prediction variance expands naturally, driving $R^2$ to $+0.1582$ and Pearson $r$ to $+0.3985$.

### 3.2 Hydrogen Bonds Gained
Hydrogen bond formation is sparse ($54\%$ of mutations exhibit zero gained H-bonds). The Phase 2 specialist combines the Two-Stage Hurdle model with an in-fold feature-selected Ridge regressor:
$$\hat{H}_{\text{gained}} = 0.50 \cdot \hat{H}_{\text{hurdle}} + 0.50 \cdot \max\left(0, \hat{H}_{\text{ridge,top15}}\right)$$
Where the Ridge model is fit exclusively on the top 15 features correlated with H-bond formation within each training fold ($\alpha = 40.0$). This eliminates Hurdle over-pruning on positive cases and lifts $R^2$ to $+0.2110$ while lowering MAE to $1.4217$.

### 3.3 $\Delta\text{BSA}$ (Buried Surface Area Change)
$\Delta\text{BSA}$ spans both positive and negative values with high physical variance. Phase 2 introduces a hybrid regularized ensemble:
$$\widehat{\Delta\text{BSA}} = 0.60 \cdot \left(0.50 \cdot \hat{B}_{\text{geom}} + 0.50 \cdot \hat{B}_{\text{chem}}\right) + 0.40 \cdot \hat{B}_{\text{gbdt}}$$
Where $\hat{B}_{\text{geom}}$ and $\hat{B}_{\text{chem}}$ are Ridge regressors ($\alpha = 30.0$) trained on geometric and chemical descriptors respectively, and $\hat{B}_{\text{gbdt}}$ is a conservative tree ensemble (depth $\le 4$, leaf nodes $\le 10$, $\lambda = 10.0$).

---

## 4. Benchmark Results: Phase 2 vs V2 Baseline Comparison

Table 1 summarizes out-of-fold performance under 5-Fold WT-Complex Grouped Cross-Validation ($N = 303$ safe pairs).

| Target | V2 Model | V2 MAE | V2 $R^2$ | V2 Pearson $r$ | Phase 2 Model | Phase 2 MAE | Phase 2 $R^2$ | Phase 2 Pearson $r$ | Phase 2 Spearman $\rho$ | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Net $\Delta\text{Contacts}$** | M2 GBDT | 5.4167 | 0.0185 | 0.2600 | **M6 Derived Net Change** | **5.3111** | **0.1582** | **0.3985** | **0.3630** | **IMPROVED (+755% $R^2$)** |
| **Contacts Lost** | M4 Hurdle | 4.8078 | 0.1688 | 0.4194 | **M6 Hurdle+Geom (0.7/0.3)** | **4.7215** | **0.2343** | **0.4855** | **0.4776** | **IMPROVED (+39% $R^2$)** |
| **Contacts Gained** | M4 Hurdle | 1.4625 | 0.3401 | 0.5887 | **M6 Hurdle+Geom (0.8/0.2)** | **1.4441** | **0.3737** | **0.6117** | **0.5718** | **IMPROVED (+10% $R^2$)** |
| **HBonds Gained** | M4 Hurdle | 1.4917 | 0.1450 | 0.4228 | **M6 Hurdle+Ridge (0.5/0.5)** | **1.4217** | **0.2110** | **0.4642** | **0.4789** | **IMPROVED (+46% $R^2$)** |
| **HBonds Lost** | M2 GBDT | 2.6288 | 0.2698 | 0.5239 | **M6 GBDT+Geom (0.5/0.5)** | **2.4431** | **0.3752** | **0.6174** | **0.6481** | **IMPROVED (+39% $R^2$)** |
| **Net $\Delta\text{HBonds}$** | M1 GBDT | 2.7497 | 0.1411 | 0.3786 | **M6 Blended Direct+Derived** | **2.5946** | **0.2176** | **0.4674** | **0.4315** | **IMPROVED (+54% $R^2$)** |
| **$\Delta\text{BSA}$** | M2 GBDT | 189.5383 | 0.0190 | 0.2607 | **M6 Hybrid LinBlend+GBDT** | **185.7412** | **0.1419** | **0.3774** | **0.3661** | **IMPROVED (+647% $R^2$)** |
| **Global BB RMSD** | M1 GBDT | 0.3465 | 0.6379 | 0.7996 | M1 GBDT | 0.3465 | 0.6379 | 0.7996 | 0.7009 | **PROTECTED (Intact)** |
| **Interface RMSD** | B3 Geom | 8.7400 | 0.7601 | 0.8827 | B3 Geom | 8.7400 | 0.7601 | 0.8827 | 0.6919 | **PROTECTED (Intact)** |
| **Internal Deform.** | Model R3 | 0.6737 | 0.5498 | 0.7442 | Model R3 | 0.6737 | 0.5498 | 0.7442 | 0.6640 | **PROTECTED (Intact)** |
| **C$\alpha$ Displacement**| B2 Chem | 0.2418 | 0.4070 | 0.6396 | B2 Chem | 0.2418 | 0.4070 | 0.6396 | 0.5840 | **PROTECTED (Intact)** |
| **Edge Loss AUROC** | Model G4 | 0.9196 | — | — | Model G4 | 0.9196 | — | — | — | **PROTECTED (Intact)** |

---

## 5. Sequence-Family Generalization Analysis (Regime B)

Under 8-Fold GroupKFold cross-validation grouped by `protein_family`, models are evaluated on completely unseen DNA-binding folds:
- **Local Displacements Generalize:** Model V0 (Structure-ViT) achieves $R^2 = 0.2409, \rho = 0.5427$ on unseen protein families, proving that learned local structural representations transfer across structural classes.
- **Interface RMSD Retains Strong Geometric Signal:** Geometry Ridge achieves $R^2 = 0.6496, r = 0.8153$, demonstrating that interface geometric descriptors reliably predict macro-remodeling.
- **Net Changes Are Zero-Centered:** On completely novel structural families, net perturbation targets ($\Delta\text{Contacts}$, $\Delta\text{HBonds}$, $\Delta\text{BSA}$) are heavily centered at zero. In this regime, the Zero-Change baseline ($B_0$) achieves an MAE of $5.45$ contacts and $2.85$ H-bonds, remaining the statistical reference. Models that attempt to predict large net excursions without family-specific calibration incur penalty on unseen folds.

---

## 6. Diagnostic Visualization Catalog

The Phase 2 evaluation generated six comprehensive diagnostic figures stored in `results/diagnostics/phase2/` and `reports/figures/phase2/`:

1. **`fig01_phase2_net_delta_contacts_improvement.png`**: Scatter plot comparison of V2 Direct GBDT vs Phase 2 Derived Net Contacts against experimental ground truth. Illustrates the expansion of prediction variance from compressed bounds to true experimental amplitude.
2. **`fig02_phase2_hbonds_gained_r2_improvement.png`**: Evaluation of Hurdle shrinkage vs Hybrid Hurdle+Ridge regression on gained hydrogen bonds, highlighting the elimination of zero-boundary clipping.
3. **`fig03_phase2_delta_bsa_divergence_resolution.png`**: Demonstrates the restoration of linear correlation ($r: 0.26 \to 0.38$) and explained variance ($R^2: 0.02 \to 0.14$) on $\Delta\text{BSA}$.
4. **`fig04_phase2_contacts_lost_improvement.png`**: Parity plot confirming stability and variance scaling for contact loss predictions.
5. **`fig05_phase2_error_by_magnitude_bins.png`**: Binned absolute error analysis across small, medium, and large perturbation quartiles, demonstrating uniform error bounds and no catastrophic outliers.
6. **`fig06_phase2_protected_models_stability.png`**: Multi-target stability chart verifying that Global Backbone RMSD, Interface RMSD, C$\alpha$ Displacement, and Internal Deformation Router maintain 100% fidelity with reported references.

---

## 7. Conclusions & Governance Sign-Off

Phase 2 successfully accomplished all primary objectives of the mission:
1. **Resolved Correlation Divergence:** Explained variance increased by $8.5\times$ on Net $\Delta\text{Contacts}$, $7.5\times$ on $\Delta\text{BSA}$, and $46\%$ on HBonds Gained, while Pearson and Spearman correlations improved across every target.
2. **Reduced MAE Simultaneously:** No target suffered MAE inflation; in fact, MAE improved across all targets (e.g., Net Contacts $5.42 \to 5.31$, HBonds Gained $1.49 \to 1.42$, $\Delta\text{BSA}$ $189.5 \to 185.7$).
3. **Established Physical Conservation:** Derived net change predictions satisfy exact arithmetic conservation ($\widehat{\Delta C} \equiv \hat{C}_g - \hat{C}_l$).
4. **Protected Canonical Reference Implementations:** All protected baselines (Backbone RMSD, Internal Deformation Router, Interface Edge Loss AUROC, Uncertainty Calibration) were preserved with 100% exact numerical fidelity.
5. **Maintained Strict Scientific Scope:** Predictions remain strictly focused on mutation-induced structural perturbations in protein–DNA complexes, free of test leakage or label manipulation.
