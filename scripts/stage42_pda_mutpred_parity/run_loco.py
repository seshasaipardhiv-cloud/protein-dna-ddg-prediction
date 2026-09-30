"""
Stage 42: Step 06 — Leave-One-Complex-Out (LOCO) Cross-Validation
=================================================================
Runs LOCO cross-validation on representative complexes to measure true out-of-scaffold generalization.
Saves:
  - results/stage42/loco_cv_metrics.csv
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd

from src.models.stage42 import compute_metrics
from src.models.stage42.inference import run_loco_cv

def main():
    print("=" * 80)
    print("STAGE 42: STEP 06 — LEAVE-ONE-COMPLEX-OUT (LOCO) CV")
    print("=" * 80)

    # Load clean non-benchmark pool
    meta_clean = pd.read_parquet("data/stage34/training_protein_mutations.parquet")
    X_clean = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
    y_clean = meta_clean['target'].values
    groups_clean = meta_clean['pdb_id'].values

    # Run LOCO on complexes with >= 5 mutations
    models = ['ridge', 'xgboost']
    records = []
    
    for m_type in models:
        kwargs = {'alpha': 10.0} if m_type == 'ridge' else {'n_estimators': 80, 'max_depth': 3}
        y_true, y_pred, m = run_loco_cv(
            X_clean, y_clean, groups=groups_clean,
            model_type=m_type, min_mutations_per_pdb=5,
            **kwargs
        )
        records.append({
            'model': m_type.upper(),
            'N_mutations': len(y_true),
            'Pearson_r': m['Pearson_r'],
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'capital_R2': m['capital_R2'],
            'SSE': m['SSE'],
        })
        print(f"  LOCO {m_type.upper():<10} (N={len(y_true)}): Pearson r = {m['Pearson_r']:.4f}, MAE = {m['MAE']:.4f}, R² = {m['capital_R2']:.4f}")

    df_loco = pd.DataFrame(records)
    df_loco.to_csv("results/stage42/loco_cv_metrics.csv", index=False)
    print("  ✓ Saved loco_cv_metrics.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
