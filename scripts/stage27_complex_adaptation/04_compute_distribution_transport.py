"""
Stage 27 - Step 04: Compute Distribution Transport (Sinkhorn OT)
================================================================
Evaluates entropic optimal transport (Sinkhorn distance) between benchmark complex
mutation distributions and training regime empirical distributions.
Validates whole-complex distribution shift without using benchmark targets.
Outputs data/stage27/ot_transport.npz and results/stage27/stage27_ot_transport.csv.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.regime_discovery import compute_sinkhorn_ot_distance

def compute_distribution_transport():
    print("=" * 80)
    print("STAGE 27 - STEP 04: COMPUTE DISTRIBUTION TRANSPORT (SINKHORN OT)")
    print("=" * 80)

    # 1. Load data
    sets_data = np.load("data/stage27/complex_sets.npz")
    regime_data = np.load("data/stage27/regime_data.npz")

    X_train = sets_data['X_train']
    cpx_train = sets_data['cpx_train']
    X_bench = sets_data['X_bench']
    cpx_bench = sets_data['cpx_bench']

    best_K = int(regime_data['best_K'])
    tr_cpx_list = regime_data['tr_cpx_list']
    bn_cpx_list = regime_data['bn_cpx_list']
    post_train = regime_data['post_train']

    # Group training mutations by assigned dominant regime
    tr_cpx_to_regime = {c: np.argmax(post_train[i]) for i, c in enumerate(tr_cpx_list)}
    regime_mut_pools = {k: [] for k in range(best_K)}
    for i, cpx in enumerate(cpx_train):
        r_id = tr_cpx_to_regime[cpx]
        regime_mut_pools[r_id].append(X_train[i])

    for k in range(best_K):
        regime_mut_pools[k] = np.array(regime_mut_pools[k], dtype=np.float64)
        print(f"  Regime {k} reference pool size: {len(regime_mut_pools[k])} mutations")

    # Compute OT distance from each benchmark complex to each regime pool
    ot_matrix = np.zeros((len(bn_cpx_list), best_K), dtype=np.float32)
    bn_cpx_to_idx = {c: np.where(cpx_bench == c)[0] for c in bn_cpx_list}

    print(f"Computing Sinkhorn OT distances for {len(bn_cpx_list)} benchmark complexes across {best_K} regimes...")
    for i, cpx in enumerate(bn_cpx_list):
        idx = bn_cpx_to_idx[cpx]
        X_cpx = X_bench[idx].astype(np.float64)
        for k in range(best_K):
            ref_pool = regime_mut_pools[k]
            # Subsample reference pool for computational efficiency if large
            if len(ref_pool) > 50:
                sub_ref = ref_pool[np.random.RandomState(42).choice(len(ref_pool), size=50, replace=False)]
            else:
                sub_ref = ref_pool
            ot_dist = compute_sinkhorn_ot_distance(X_cpx, sub_ref, epsilon=0.2, max_iter=50)
            ot_matrix[i, k] = ot_dist

    out_file = "data/stage27/ot_transport.npz"
    np.savez_compressed(
        out_file,
        ot_matrix=ot_matrix,
        bn_cpx_list=bn_cpx_list,
        best_K=best_K
    )

    # Export CSV for inspection
    df_ot = pd.DataFrame({"pdb_id": bn_cpx_list})
    for k in range(best_K):
        df_ot[f"ot_dist_regime_{k}"] = ot_matrix[:, k]
    df_ot["min_ot_regime"] = np.argmin(ot_matrix, axis=1)

    os.makedirs("results/stage27", exist_ok=True)
    df_ot.to_csv("results/stage27/stage27_ot_transport.csv", index=False)

    print(f"Saved OT transport matrix to {out_file}:")
    print(f"  Matrix shape: {ot_matrix.shape}")
    print(f"  Mean OT distance: {np.mean(ot_matrix):.4f}")
    print("Step 04 complete.")
    print("=" * 80)

if __name__ == '__main__':
    compute_distribution_transport()
