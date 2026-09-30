# PDA-MutPred Baseline Model Specification & Audit Report

## 1. Executive Summary & Reproduction Designation

* **Baseline Model Name:** Modified PDA-MutPred Reproduction Baseline
* **Primary Reference:** Harini et al., *PDA-MutPred: Reliable prediction of binding affinity change upon mutation in protein-DNA complexes*, *Int. J. Biol. Macromol.* 373: 153205 (2026).
* **Dataset Scope:** 976 ProNAB-derived protein-DNA single-point mutations across 93 unique PDB complexes.
* **Feature Scope:** Exactly **29 verified predictor dimensions** (all structural, energetic, physicochemical, network, and DNA topological features).
* **FoldX Treatment:** Column `DeltaDeltaG_fold` is strictly excluded from model inputs (0 imputation, 0 synthetic substitution).
* **Scientific Designation:** *"Modified PDA-MutPred reproduction baseline using 29 reproducible predictor dimensions."*

---

## 2. Machine Learning Algorithm & Model Architecture (Task 1)

* **Primary Algorithm:** **Gradient Boosting Regressor (GBDT / XGBoost)**
  * *Architecture:* Tree-based gradient boosting ensemble minimizing mean squared error by iteratively fitting regression trees to the pseudo-residuals of preceding trees.
* **Secondary / Reference Model:** **Random Forest Regressor (RF)**
  * *Architecture:* Bagging ensemble of de-correlated decision trees with bootstrap aggregation.
* **Comparison Linear Baseline:** **Ridge Regression (L2-regularized linear model)** to assess the linear baseline performance.
* **Loss Function:** Mean Squared Error (MSE):
  $$\mathcal{L}(y, \hat{y}) = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$
* **Hyperparameter Specifications (GBDT Baseline):**
  * `n_estimators`: 100 to 300
  * `learning_rate`: 0.05 to 0.1
  * `max_depth`: 3 to 5
  * `subsample`: 0.8
  * `min_samples_split`: 4
  * `random_state`: 42 (deterministic reproducibility)

---

## 3. Data Splitting & Cross-Validation Protocol (Task 2)

* **Cross-Validation Scheme:** Standard **10-Fold Cross-Validation** (`KFold(n_splits=10, shuffle=True, random_state=42)`).
* **Fold Allocation:**
  * Total samples: 976
  * Each fold: ~97-98 validation samples, ~878-879 training samples.
* **Official Blind-Test Split Note:** The original PDA-MutPred paper reported a 100-mutation independent blind test set partitioned from their 1,169-mutation private benchmark. Because the authors did not publish the exact sample IDs of those 100 mutations, **we do not invent or artificially sample a pseudo-blind test set**. 10-fold cross-validation across all 976 validated mutations serves as the rigorous, leakage-free benchmark evaluation.

---

## 4. Target Variable Specification (Task 3)

* **Target Variable:** Experimental binding affinity change ($\Delta\Delta G$).
* **Task Formulation:** Supervised Continuous Regression.
* **Units:** $	ext{kcal/mol}$.
* **Thermodynamic Sign Convention:**
  $$\Delta\Delta G = \Delta G_{mut} - \Delta G_{wt}$$
  * $\Delta\Delta G < 0$: Mutation decreases binding affinity / destabilizes the complex.
  * $\Delta\Delta G > 0$: Mutation increases binding affinity / stabilizes the complex.
* **Target Statistics (Dataset):**
  * Range: $-6.19	ext{ kcal/mol}$ to $+3.03	ext{ kcal/mol}$
  * Mean: $-0.222	ext{ kcal/mol}$
  * Standard Deviation: $0.985	ext{ kcal/mol}$

---

## 5. Input Features & Preprocessing Pipeline (Task 4)

* **Input Dimension Count:** Exactly **29 continuous and one-hot predictor columns**:
  1. `N_contacts_total` (Interface contacts)
  2-10. `N_contacts_CC`, `N_contacts_CN`, `N_contacts_CO`, `N_contacts_NN`, `N_contacts_NO`, `N_contacts_OO`, `N_contacts_CP`, `N_contacts_NP`, `N_contacts_OP`
  11. `E_contact_potential` (Statistical contact potential)
  12-13. `N_HB_sidechain`, `N_HB_backbone` (Hydrogen bonding)
  14-16. `RSA_complex`, `RSA_free`, `Delta_ASA_binding` (Solvent accessibility)
  17-20. `SS_Helix`, `SS_Sheet`, `SS_Turn`, `SS_Coil` (Secondary structure one-hot)
  21-25. `Delta_Hydropathy`, `Delta_Volume`, `Delta_Charge`, `Delta_pI`, `Delta_MW` (Physicochemical shifts)
  26-28. `RIN_Closeness`, `RIN_Degree`, `RIN_Betweenness` (Residue interaction network centralities)
  29. `DNA_IsDoubleStranded` (DNA strandedness topology)
* **Preprocessing & Scaling:**
  * Standardization: Z-score scaling ($x' = (x - \mu) / \sigma$) fitted **strictly on the training fold** and transformed onto the validation fold to eliminate data leakage.
  * Target Isolation: `DeltaDeltaG` is strictly separated as the regression target $y$.

---

## 6. Official Repository Code Audit (Task 5)

Audited Repository: `https://github.com/Harinikannan98/PDA-Mut-Pred`
* **Model Training Script:** **ABSENT** from the public GitHub repository (no model fitting, grid search, or cross-validation training code is committed).
* **Trained Model Checkpoints:** **ABSENT** from the public GitHub repository (no `.pkl`, `.joblib`, `.pt`, or `.onnx` files).
* **Inference Frontend:** `pdpredict_new_github.py` contains incomplete web-server CGI script logic truncated at line 286.
* **Conclusion:** The model training pipeline must be implemented cleanly and deterministically in Scikit-Learn using the exact algorithmic specifications, loss functions, and cross-validation protocols established in the published paper.

---

## 7. Model Evaluation Metrics (Task 4)

1. **Pearson Correlation Coefficient ($r_p$):**
   $$r_p = \frac{\sum_{i=1}^N (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum_{i=1}^N (y_i - \bar{y})^2} \sqrt{\sum_{i=1}^N (\hat{y}_i - \bar{\hat{y}})^2}}$$
2. **Spearman Rank Correlation Coefficient ($r_s$ / $\rho$):**
   $$r_s = 1 - \frac{6 \sum d_i^2}{N(N^2 - 1)}$$
3. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i| \quad (\text{kcal/mol})$$
4. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2} \quad (\text{kcal/mol})$$
5. **Coefficient of Determination ($R^2$):**
   $$R^2 = 1 - \frac{\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\sum_{i=1}^N (y_i - \bar{y})^2}$$

---

## 8. Published PDA-MutPred Results vs Reproduction Scope

| Evaluation Setting | Metric | Published PDA-MutPred (2026) | Reproduction Baseline Scope |
|---|---|---:|---|
| **10-Fold Cross-Validation** | Pearson $r$ | **0.69** | To be evaluated on 976 mutations (29 features) |
| **10-Fold Cross-Validation** | MAE | **0.73 kcal/mol** | To be evaluated on 976 mutations (29 features) |
| **10-Fold Cross-Validation** | RMSE | Reported in sub-tables | To be evaluated on 976 mutations (29 features) |
| **Independent Blind Test** | Pearson $r$ | **0.65** | N/A (Blind test mutation IDs unpublished) |
| **Independent Blind Test** | MAE | **0.60 kcal/mol** | N/A (Blind test mutation IDs unpublished) |

---

## 9. Transparent Reproduction Boundary

| Aspect | Published PDA-MutPred (2026) | Our Reproduction Baseline | Audit Status |
|---|---|---|---|
| **Dataset Source** | ProNAB (1,169 records) | ProNAB-derived (976 records) | **Documented & Frozen** |
| **Complexes** | 256 PDB complexes | 93 PDB complexes | **100% Downloaded & Verified** |
| **Predictor Features** | 30 dimensions (with FoldX) | 29 dimensions (FoldX excluded) | **Documented & QC'd** |
| **Model Algorithm** | Gradient Boosting (GBDT/XGBoost) | Gradient Boosting Regressor | **Exact Algorithm Specification** |
| **Evaluation** | 10-fold CV + 100 blind test | 10-fold Cross-Validation | **Rigorous & Leakage-Free** |
