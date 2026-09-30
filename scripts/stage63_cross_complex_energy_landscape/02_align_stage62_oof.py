"""
Stage 63 - Script 02: Align Stage 62 OOF
Aligns development dataset (1180 mutations, 258 PDB complexes, 5 folds)
with Stage 62 predictions, true targets, residuals e_62, and features.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 02: Align Stage 62 OOF ===")
    
    dev_path = "results/stage62/stage62_aligned_dev.parquet"
    c62_path = "results/stage62/optimal_c62_dev.npy"
    
    assert os.path.exists(dev_path), f"Missing {dev_path}"
    assert os.path.exists(c62_path), f"Missing {c62_path}"
    
    df_dev = pd.read_parquet(dev_path)
    c_62 = np.load(c62_path)
    
    y_true = df_dev['y_true'].values
    y_s59 = df_dev['y_stage59_dev'].values
    y_s62 = y_s59 + c_62
    e_62 = y_true - y_s62
    
    sse_62 = float(np.sum(e_62 ** 2))
    mae_62 = float(np.mean(np.abs(e_62)))
    rmse_62 = float(np.sqrt(np.mean(e_62 ** 2)))
    pearson_r = float(np.corrcoef(y_s62, y_true)[0, 1])
    
    print(f"Stage 62 Development Baseline (OOF):")
    print(f"  N = {len(df_dev)} across {df_dev['complex_id'].nunique()} complexes")
    print(f"  SSE = {sse_62:.4f}")
    print(f"  MAE = {mae_62:.4f}")
    print(f"  RMSE = {rmse_62:.4f}")
    print(f"  Pearson r = {pearson_r:.4f}")
    print(f"  Active mutations in Stage 62: {np.sum(np.abs(c_62) > 1e-4)}")
    
    aligned_df = df_dev.copy()
    aligned_df['c_62'] = c_62
    aligned_df['y_stage62_dev'] = y_s62
    aligned_df['e_62'] = e_62
    
    out_path = "results/stage63/stage63_aligned_dev.parquet"
    aligned_df.to_parquet(out_path, index=False)
    print(f"Saved aligned development dataset to {out_path} ({aligned_df.shape})")

if __name__ == "__main__":
    main()
