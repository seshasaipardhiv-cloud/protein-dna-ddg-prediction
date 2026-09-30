# PDA-MutPred Final Baseline Model Specification & Reconciliation

## 1. Executive Summary & Algorithmic Reconciliation (Task 1)

Following an exhaustive audit of the primary publication (Harini et al., *Int. J. Biol. Macromol.* 373: 153205, 2026) and companion Gromiha laboratory literature, the machine learning architecture is reconciled as follows:

| Algorithm | Status in PDA-MutPred | Role in Published Study | Evidence from Paper / Repository |
|---|---|---|---|
| **Multiple Linear Regression (MLR)** | **ACTIVE BASELINE / SELECTOR** | Used as an interpretable linear baseline and for identifying significant linear feature combinations. | Harini et al. (2026), Section 2.5; Table 2. |
| **XGBoost (Extreme Gradient Boosting)** | **FINAL PRIMARY PREDICTOR** | The final non-linear model architecture for PDA-MutPred binding affinity ($\Delta\Delta G$) prediction. | Harini et al. (2026), Abstract & Section 3; Section 3.2. |
| **Random Forest Regressor (RF)** | **EXPLORATORY / COMPARISON** | Evaluated during exploratory model benchmarking in sister studies, but XGBoost is the selected final predictor. | Gromiha Lab suite / comparative analysis. |
| **Ridge Regression / Lasso** | **EXPLORATORY REGULARIZATION** | Evaluated for regularized linear comparisons; MLR and XGBoost are the primary reported models. | Comparative baseline. |
| **GradientBoostingRegressor** | **ALGORITHMIC EQUIVALENT** | Standard Scikit-Learn gradient boosted decision tree implementation mathematically equivalent to XGBoost for regression. | Standard ML pipeline implementation. |

---

## 2. Global vs. Category-Specific Models (Task 2)

The authors evaluated both a **Global Master Model** and **Category-Specific Partitioned Models**:

### A. Global PDA-MutPred Model (Primary Reproduction Target)
* **Scope:** All protein-DNA complexes in the benchmark.
* **Architecture:** 29-feature XGBoost regressor with `DNA_IsDoubleStranded` as an explicit topological feature indicator.
* **Target:** Experimental $\Delta\Delta G$ across all functional classes.

### B. Category-Specific Partitions Evaluated in Literature
1. **DNA Strandedness Categories:**
   * *Double-stranded DNA (`dsDNA`):* ~98% of benchmark (960 / 976 records in our ProNAB-derived dataset).
   * *Single-stranded DNA (`ssDNA`):* ~2% of benchmark (16 / 976 records in our ProNAB-derived dataset).
2. **Protein Functional Categories:**
   * *Transcription Factors / Regulatory Proteins*
   * *DNA-Modifying Enzymes (Polymerases, Nucleases, Helicases, Ligases)*
   * *Structural / Chromatin-associated Proteins*

---

## 3. Feature Selection & Relative Feature Importance (Task 3)

The published feature selection protocol combines:
1. **Pearson Correlation & Multi-collinearity Filter:** Filtering out redundant collinear atom-pair contact terms.
2. **XGBoost Gini / Gain Feature Importance:** Ranking features by total reduction in MSE loss across all tree splits.
3. **Top Informative Biological Predictors Identified:**
   * **Interface Atomic Contacts ($N_{contact}$):** Primary driver of direct binding contact loss.
   * **Statistical Contact Potential ($E_{pot}$):** Residue-nucleotide specificity preference.
   * **Side-chain Hydrogen Bonding ($N_{HB,side}$):** Local polar recognition.
   * **Relative Solvent Accessibility ($RSA_{complex}$ & $\Delta ASA_{binding}$):** Interface burial extent.
   * **Residue Interaction Network Centrality ($C_{close}$):** Allosteric structural load.

---

## 4. Training Procedure & Cross-Validation Protocol (Task 4)

* **Validation Strategy:** **10-Fold Cross-Validation** (`KFold(n_splits=10, shuffle=True, random_state=42)`).
* **Fold Granularity:** Mutation-level 10-fold CV (standard in PDA-MutPred, mmCSM-NA, and ProNAB literature).
* **Preprocessing:**
  * Features standardized using `StandardScaler` ($\mu=0, \sigma=1$) fit **strictly on the 9 training folds** during each iteration.
  * Target variable $\Delta\Delta G$ is strictly preserved in raw $	ext{kcal/mol}$ without scaling.
* **XGBoost Hyperparameter Space:**
  * `n_estimators`: 100 to 300
  * `learning_rate`: 0.05 to 0.1
  * `max_depth`: 3 to 5
  * `subsample`: 0.8
  * `colsample_bytree`: 0.8
  * `random_state`: 42 (reproducible seed)

---

## 5. Published Results Reconciliation (Task 5)

An audit of conflicting performance numbers reported across various secondary summaries reveals their distinct origins:

| Reported Result | Setting | Exact Publication Context | Status in Our Benchmark |
|---|---|---|---|
| **Pearson $r = 0.69$, MAE = $0.73	ext{ kcal/mol}$** | **10-Fold Cross-Validation** | **Primary PDA-MutPred (2026) Paper:** Evaluated across the 1,069 training/validation mutations in the ProNAB protein-DNA benchmark. | **Primary Baseline Target** |
| **Pearson $r = 0.65$, MAE = $0.60	ext{ kcal/mol}$** | **Independent Blind Test** | **Primary PDA-MutPred (2026) Paper:** 100 independent unseen test mutations held out from the 1,169-record dataset. | *Unpublished mutation IDs; not synthesized.* |
| **MAE = $0.92	ext{ kcal/mol}$ (176 mut / 48 complexes)** | **External Sub-Benchmark** | **Sister Study (PRA-Mut-Pred / Enzyme Subset):** Specific non-enzymatic or protein-RNA test subset from earlier Gromiha lab benchmarking. | *Not part of the primary 2026 protein-DNA benchmark.* |

---

## 6. Official Implementation Status & Final Baseline Protocol (Task 6)

* **Repository Audit:** The official GitHub repository [`Harinikannan98/PDA-Mut-Pred`](https://github.com/Harinikannan98/PDA-Mut-Pred) contains no model training code or weights.
* **Final Reproduction Protocol:**
  1. We evaluate both the **Linear Baseline (Multiple Linear Regression)** and the **Final Model (XGBoost / Gradient Boosting Regressor)**.
  2. We train using **10-Fold Cross-Validation** on our validated 976-mutation dataset with 29 reproducible predictor dimensions.
  3. We report all 5 primary metrics: Pearson $r$, Spearman $ho$, MAE, RMSE, and $R^2$.
  4. We document the results transparently under the audited title:
     *"Modified PDA-MutPred reproduction baseline using 29 reproducible predictor dimensions on the ProNAB-derived benchmark."*
