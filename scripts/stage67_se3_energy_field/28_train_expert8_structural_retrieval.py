"""
Stage 67 - Script 28: Train Expert 8 - Structure-First Retrieval Model
Case-based analogue model retrieving structurally similar transformations under LOCO separation.
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 28: Training Expert 8 (Structural Retrieval Model) ===")

    ret = np.load("results/stage67/stage67_case_based_retrieval.npz")
    y_dev_ret = ret['y_retrieval_dev']
    y_bm_ret  = ret['y_retrieval_bm']

    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")
    y_dev = dev_df['y_true'].values

    sse_oof = float(np.sum((y_dev - y_dev_ret)**2))
    print(f"  Expert 8 OOF SSE: {sse_oof:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y_dev,
        'pred_expert8_retrieval': y_dev_ret
    })
    out_df.to_csv("results/stage67/stage67_expert8_retrieval_oof.csv", index=False)

    np.savez_compressed("results/stage67/stage67_expert8_preds.npz", oof=y_dev_ret, bench=y_bm_ret)
    print("  Saved Expert 8 predictions.")

if __name__ == "__main__":
    main()
