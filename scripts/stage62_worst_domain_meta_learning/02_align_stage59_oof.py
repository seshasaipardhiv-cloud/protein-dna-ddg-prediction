"""
Stage 62 - Script 02: Align Stage 59 OOF
Aligns development dataset (1180 mutations, 258 PDB complexes, 5 folds)
with Stage 59 out-of-fold predictions, true targets, residuals, and PDA features.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 02: Align Stage 59 OOF ===")
    
    oof_path = "results/stage60/stage60_oof_predictions.csv"
    pda_path = "results/stage42/pda_features_train_clean.parquet"
    pool_path = "data/expanded/expanded_train_pool.csv"
    
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    assert os.path.exists(pda_path), f"Missing {pda_path}"
    assert os.path.exists(pool_path), f"Missing {pool_path}"
    
    df_oof = pd.read_csv(oof_path)
    df_pda = pd.read_parquet(pda_path)
    df_pool = pd.read_csv(pool_path)
    
    assert len(df_oof) == 1180, f"Expected 1180 rows in oof, got {len(df_oof)}"
    assert len(df_pda) == 1180, f"Expected 1180 rows in pda, got {len(df_pda)}"
    assert len(df_pool) == 1180, f"Expected 1180 rows in pool, got {len(df_pool)}"
    
    # Compute Stage 59 Dev metrics
    y_true = df_oof['y_true'].values
    y_s59 = df_oof['y_stage59_dev'].values
    e_59 = y_true - y_s59
    
    dev_sse = float(np.sum(e_59 ** 2))
    dev_mae = float(np.mean(np.abs(e_59)))
    dev_rmse = float(np.sqrt(np.mean(e_59 ** 2)))
    
    print(f"Stage 59 Development Baseline (OOF):")
    print(f"  N = {len(df_oof)} across {df_oof['complex_id'].nunique()} complexes")
    print(f"  SSE = {dev_sse:.4f}")
    print(f"  MAE = {dev_mae:.4f}")
    print(f"  RMSE = {dev_rmse:.4f}")
    
    # Assemble unified development dataset
    aligned_df = df_oof[['complex_id', 'wild_type', 'mutant', 'fold', 'y_true', 'y_stage59_dev']].copy()
    aligned_df['e_59'] = e_59
    aligned_df['source'] = df_pool['source'].values
    aligned_df['temperature'] = df_pool['temperature'].values
    
    # Add PDA features
    for col in df_pda.columns:
        aligned_df[col] = df_pda[col].values
        
    out_path = "results/stage62/stage62_aligned_dev.parquet"
    aligned_df.to_parquet(out_path, index=False)
    print(f"Saved aligned development data to {out_path} ({aligned_df.shape})")

if __name__ == "__main__":
    main()
