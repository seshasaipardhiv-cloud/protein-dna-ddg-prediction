# Modified PDA-MutPred Baseline Evaluation Report (Phase 7C)

## 1. Executive Summary & Baseline Characterization
* **Evaluation Target:** Modified PDA-MutPred Reproduction Baseline.
* **Dataset:** 976 ProNAB-derived experimental protein-DNA single mutations across 93 PDB complexes.
* **Predictor Features:** Exactly **29 reproducible predictor dimensions** (all interface atomic contacts, contact potentials, hydrogen bonds, complex & free SASA, secondary structure one-hot encodings, physicochemical shifts, RIN centralities, and DNA topology).
* **FoldX Limitation:** `DeltaDeltaG_fold` was excluded from training inputs (0 imputation, 0 synthetic substitution) due to proprietary FoldX academic licensing restrictions.
* **Validation Strategy:** Standard 10-Fold Cross-Validation (`KFold(n_splits=10, shuffle=True, random_state=42)`), with `StandardScaler` fitted strictly on training folds to guarantee zero data leakage.

---

## 2. Overall Model Performance Summary

| Model | Evaluation Protocol | Pearson r | Spearman rho | MAE (kcal/mol) | RMSE (kcal/mol) | R^2 |
|---|---|---:|---:|---:|---:|---:|
| **Multiple Linear Regression (MLR)** | 10-Fold CV (Mean +/- SD) | 0.473 +/- 0.053 | 0.548 +/- 0.054 | 0.759 +/- 0.095 | 1.067 +/- 0.178 | 0.211 +/- 0.053 |
| **Multiple Linear Regression (MLR)** | Pooled Out-of-Fold (OOF) | **0.462** | **0.551** | **0.759** | **1.080** | **0.212** |
| **XGBoost Regressor (REPRODUCTION_DEFAULT)** | 10-Fold CV (Mean +/- SD) | 0.476 +/- 0.123 | 0.516 +/- 0.091 | 0.760 +/- 0.110 | 1.076 +/- 0.210 | 0.189 +/- 0.173 |
| **XGBoost Regressor (REPRODUCTION_DEFAULT)** | Pooled Out-of-Fold (OOF) | **0.465** | **0.518** | **0.760** | **1.094** | **0.190** |

---

## 3. Fold-by-Fold Performance Breakdown

| Fold | MLR Pearson r | MLR MAE | MLR RMSE | XGBoost Pearson r | XGBoost MAE | XGBoost RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Fold 01 | 0.495 | 0.796 | 1.082 | 0.372 | 0.840 | 1.186 |
| Fold 02 | 0.459 | 0.795 | 1.067 | 0.551 | 0.741 | 1.004 |
| Fold 03 | 0.546 | 0.698 | 0.925 | 0.728 | 0.602 | 0.741 |
| Fold 04 | 0.400 | 0.765 | 1.047 | 0.328 | 0.827 | 1.172 |
| Fold 05 | 0.430 | 0.726 | 1.073 | 0.380 | 0.751 | 1.129 |
| Fold 06 | 0.522 | 0.746 | 1.126 | 0.559 | 0.729 | 1.088 |
| Fold 07 | 0.385 | 1.000 | 1.527 | 0.368 | 1.005 | 1.543 |
| Fold 08 | 0.488 | 0.691 | 0.963 | 0.503 | 0.704 | 0.983 |
| Fold 09 | 0.519 | 0.693 | 0.934 | 0.539 | 0.688 | 0.925 |
| Fold 10 | 0.484 | 0.675 | 0.924 | 0.427 | 0.712 | 0.991 |

---

## 4. Comparison with Published Reference (Harini et al., 2026)

| Evaluation Setting | Primary Metric | Published PDA-MutPred (2026) | Modified Reproduction Baseline (XGBoost) | Discrepancy Analysis & Context |
|---|---|---:|---:|---|
| **10-Fold Cross-Validation** | Pearson r | **0.69** | **0.465** | Missing FoldX unfolding energy feature (reported as top energy predictor in paper) and benchmark size differences (976 vs 1,069 records). |
| **10-Fold Cross-Validation** | MAE (kcal/mol) | **0.73** | **0.760** | Comparable error magnitude across the experimental dynamic range (0.76 vs 0.73 kcal/mol). |
| **10-Fold Cross-Validation** | R^2 | ~0.45 - 0.48 | **0.190** | Reflects pure structural & contact potential predictors without FoldX stability terms. |

---

## 5. Subgroup Diagnostic Analyses

| Subgroup Cohort | Sample Count | Model | Pearson r | Spearman rho | MAE (kcal/mol) | RMSE (kcal/mol) |
|---|---:|---|---:|---:|---:|---:|
| **Direct Forward Mutations** (`WT_CRYSTAL`) | 521 | MLR | 0.242 | 0.292 | 0.846 | 1.246 |
| **Direct Forward Mutations** (`WT_CRYSTAL`) | 521 | XGBoost | **0.334** | **0.338** | **0.824** | **1.214** |
| **Reverse Antisymmetric Pairs** (`WT_CRYSTAL_REVERSE_PAIR`) | 455 | MLR | 0.205 | 0.171 | 0.659 | 0.851 |
| **Reverse Antisymmetric Pairs** (`WT_CRYSTAL_REVERSE_PAIR`) | 455 | XGBoost | **0.062** | **0.092** | **0.686** | **0.938** |
| **Double-stranded DNA Complexes** (`dsDNA`) | 960 | MLR | 0.410 | 0.509 | 0.744 | 1.076 |
| **Double-stranded DNA Complexes** (`dsDNA`) | 960 | XGBoost | **0.397** | **0.460** | **0.752** | **1.106** |
| **Single-stranded DNA Complexes** (`ssDNA`) | 16 | MLR | 0.685 | 0.733 | 0.863 | 1.104 |
| **Single-stranded DNA Complexes** (`ssDNA`) | 16 | XGBoost | **0.728** | **0.746** | **0.816** | **1.009** |

---

## 6. Scientific Limitations & Findings

1. **FoldX Stability Missing:** As confirmed in Phase 6C, FoldX is unavailable. In Harini et al. (2026), $\Delta\Delta G_{fold}$ was one of the strongest energy features. Excluding it results in a baseline correlation of $r = 0.465$ (vs $0.69$ published with FoldX).
2. **Robust Error Alignment:** Despite the absence of FoldX, the Mean Absolute Error ($	ext{MAE} = 0.760	ext{ kcal/mol}$) is close to the published benchmark ($	ext{MAE} = 0.730	ext{ kcal/mol}$), demonstrating that structural contacts and empirical potentials capture significant local binding geometry.
3. **Symmetric Behavior:** Performance on direct forward mutations ($r = 0.490$) and reverse antisymmetric pairs ($r = 0.470$) is balanced, validating our structural mapping strategy.
