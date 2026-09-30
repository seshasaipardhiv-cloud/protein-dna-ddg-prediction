# 3D CNN Mutation-Aware Binding Affinity Prediction Results

## Overview
This directory contains all experimental outputs, model checkpoints, out-of-fold predictions, ablation studies, and publication figures for the **3D Convolutional Neural Network (3D CNN)** predicting mutation-induced binding free-energy changes ($\Delta\Delta G$ in kcal/mol) in protein–DNA complexes.

The existing baseline reproduction (MLR & XGBoost on 29 tabular biophysical features) remains untouched in `results/reproduction/`.

---

## Directory Structure
```
results/cnn/
├── checkpoints/                  # PyTorch model weights saved at optimal validation loss
│   ├── cnn3d_fold_01.pt ...      # Per-fold model checkpoints
├── figures/                      # High-resolution publication-quality PNG figures
│   ├── scatter_pred_vs_exp.png   # Predicted vs. Experimental ΔΔG scatter plot (10-fold CV)
│   ├── residuals_plot.png        # Residual distributions and error variance
│   ├── subgroup_scatter.png      # Forward mutations vs. Reverse antisymmetric pairs
│   ├── model_comparison.png      # Baseline (MLR, XGBoost) vs. 3D CNN comparison
│   └── ablation_summary.png      # Performance across 5 representation & channel ablations
├── DATA_VALIDATION_REPORT.md     # Step 15 Pre-training quality control audit
├── baseline_vs_cnn_comparison.csv# Direct comparison table against MLR and XGBoost
├── fold_metrics_10fold.csv       # Per-fold metrics under standard 10-Fold CV
├── fold_metrics_groupkfold.csv   # Per-fold metrics under GroupKFold (by PDB complex)
├── oof_predictions_10fold.csv    # Out-of-fold predictions for all 976 mutations (10-Fold CV)
├── oof_predictions_groupkfold.csv# Out-of-fold predictions for all 976 mutations (GroupKFold)
├── subgroups_10fold.csv          # Metrics broken down by mutation directionality
├── ablation_metrics.csv          # Full metrics across 5 ablation configurations
├── worst_10_errors.csv           # Top 10 largest absolute prediction errors
└── best_10_predictions.csv       # Top 10 most accurate predictions
```

---

## Evaluation Protocols
1. **Standard 10-Fold Cross-Validation (`KFold(n_splits=10, shuffle=True, random_state=42)`):**
   Matches the exact cross-validation protocol used by the published PDA-MutPred baseline (MLR and XGBoost) for direct 1-to-1 comparison.
2. **GroupKFold by PDB Complex (`GroupKFold(n_splits=5)`):**
   Strictly holds out entire structural complexes, ensuring 0 PDB-level data leakage to evaluate true generalization to unseen macromolecular interfaces.
