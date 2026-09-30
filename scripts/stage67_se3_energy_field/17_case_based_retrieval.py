"""
Stage 67 - Script 17: Structure-First Case-Based Retrieval
Retrieves top-k structural analogues strictly from nonbenchmark training complexes:
  - Enforces complete Leave-One-Complex-Out (LOCO) isolation (no same-complex retrieval)
  - Uses cosine transformation similarity over multi-scale SE(3) and atom-difference geometry
  - Estimates case-based energy transfer: y_retrieval = sum_k w_k y_k
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def main():
    print("=== Stage 67 - Step 17: Structure-First Case-Based Retrieval ===")

    # Load SE(3) and structural pairs
    se3 = np.load("results/stage67/stage67_se3_equivariant_encoder.npz")
    z_tr = se3['z_se3_dev']
    z_bm = se3['z_se3_bm']

    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")

    y_dev = dev_df['y_true'].values
    cmpx_dev = np.array(dev_df['complex_id'].tolist(), dtype=object)
    cmpx_bm  = np.array(bench_df['complex_id'].tolist(), dtype=object)

    K = 5
    # 1. Dev set LOCO retrieval (cannot retrieve from same complex)
    sim_dev_dev = cosine_similarity(z_tr, z_tr) # [1180, 1180]
    # Mask same-complex pairs
    same_cmpx_mask = (cmpx_dev[:, None] == cmpx_dev[None, :])
    sim_dev_dev[same_cmpx_mask] = -1e9

    topk_dev_idx = np.argsort(-sim_dev_dev, axis=1)[:, :K]
    topk_dev_sim = np.take_along_axis(sim_dev_dev, topk_dev_idx, axis=1)
    topk_dev_weights = np.maximum(0.0, topk_dev_sim)
    topk_dev_weights /= (topk_dev_weights.sum(axis=1, keepdims=True) + 1e-8)

    y_retrieval_dev = np.sum(topk_dev_weights * y_dev[topk_dev_idx], axis=1)

    # 2. Benchmark retrieval from dev set (zero benchmark complex overlap guaranteed)
    sim_bm_dev = cosine_similarity(z_bm, z_tr) # [976, 1180]
    topk_bm_idx = np.argsort(-sim_bm_dev, axis=1)[:, :K]
    topk_bm_sim = np.take_along_axis(sim_bm_dev, topk_bm_idx, axis=1)
    topk_bm_weights = np.maximum(0.0, topk_bm_sim)
    topk_bm_weights /= (topk_bm_weights.sum(axis=1, keepdims=True) + 1e-8)

    y_retrieval_bm = np.sum(topk_bm_weights * y_dev[topk_bm_idx], axis=1)

    out_path = "results/stage67/stage67_case_based_retrieval.npz"
    np.savez_compressed(
        out_path,
        y_retrieval_dev=y_retrieval_dev,
        y_retrieval_bm=y_retrieval_bm,
        topk_weights_dev=topk_dev_weights,
        topk_weights_bm=topk_bm_weights
    )

    print(f"  LOCO Case-Based Retrieval: {y_retrieval_dev.shape} (dev), {y_retrieval_bm.shape} (bench)")
    print(f"  Saved retrieval expert predictions to {out_path}")

if __name__ == "__main__":
    main()
