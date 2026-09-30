"""
Stage 64 - Script 03: Align Stage 62 OOF
Loads Stage 62 out-of-fold predictions for the 1180 protein mutations,
aligns with PDA features, and computes e_62 = y_true - y_stage62_oof.

DNA mutations do NOT have Stage 62 OOF predictions — they are only used
as auxiliary signal for the DNA specialist and cross-partner tensor.
"""
import os, json
import numpy as np, pandas as pd

def main():
    print("=== Stage 64 - Step 03: Align Stage 62 OOF ===")

    # Load governance
    gov = json.load(open("results/stage64/stage64_governance.json"))
    assert not gov["BENCHMARK_ACCESS_ALLOWED"]

    # Load Stage62 OOF dev predictions (protein only: 1180)
    oof_s62_path = "results/stage62/optimal_c62_dev.npy"
    oof_s60_path = "results/stage60/stage60_oof_predictions.csv"
    assert os.path.exists(oof_s62_path), f"Missing {oof_s62_path}"
    assert os.path.exists(oof_s60_path)

    oof_s60 = pd.read_csv(oof_s60_path)
    c62_oof  = np.load(oof_s62_path)
    assert len(oof_s60) == 1180
    assert len(c62_oof) == 1180

    # Compute Stage 62 OOF predictions
    y_true   = oof_s60['y_true'].values
    y_s59    = oof_s60['y_stage59_dev'].values
    y_s62    = y_s59 + c62_oof
    e_62     = y_true - y_s62

    # Load PDA features for protein training set
    pda_tr   = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
    assert len(pda_tr) == 1180

    # Build aligned dev dataframe
    aligned = oof_s60[['complex_id','wild_type','mutant','fold','y_true','y_stage59_dev']].copy()
    aligned['mutation_operator'] = oof_s60['mutation_operator']
    aligned['c_62_oof']     = c62_oof
    aligned['y_stage62_oof'] = y_s62
    aligned['e_62']          = e_62

    # Add PDA features
    for col in pda_tr.columns:
        aligned[col] = pda_tr[col].values

    sse_59 = float(np.sum((y_true - y_s59)**2))
    sse_62 = float(np.sum(e_62**2))
    print(f"  Dev SSE Stage59: {sse_59:.4f}")
    print(f"  Dev SSE Stage62 (OOF): {sse_62:.4f}")
    print(f"  e_62 mean={e_62.mean():.4f}, std={e_62.std():.4f}, skew={float(pd.Series(e_62).skew()):.4f}")
    print(f"  Dev complexes: {aligned['complex_id'].nunique()}")

    out = "results/stage64/stage64_aligned_dev.parquet"
    aligned.to_parquet(out, index=False)
    print(f"  Saved to {out} ({aligned.shape})")

if __name__ == "__main__":
    main()
