"""
Stage 35 — Step 04: Train Residual Blocks & Component-Level Decomposition
=========================================================================
Evaluates individual mmCSM component blocks:
1. Graph Topology & Shell Distance Signatures (15 features)
2. Dynamics & Flexibility (4 features)
3. Residue Interaction Network (11 features)
4. Physicochemical Mutation Properties (26 features)
5. Block Combinations (Graph+Dynamics, Graph+Network, Graph+Phys, Net+Phys, Full mmCSM)
6. Target A (Centered Raw Injection) vs Target B (Direct Residual Regression)
Saves:
- results/stage35/stage35_feature_block_results.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import (
    get_feature_block,
    MMCSMResidualModel,
    compute_metrics,
    STAGE26_BASELINE,
)
from src.models.stage34 import augment_features_reverse


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 04: TRAIN COMPONENT-LEVEL RESIDUAL BLOCKS")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)
    os.makedirs("data/stage35", exist_ok=True)

    # 1. Load Data
    X_train_full = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_bench_full = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_train = meta_train['target'].values
    groups = meta_train['pdb_id'].values

    # Stage 26 baseline & ground truth
    s31_bench = np.load("data/stage31/final_benchmark_predictions.npz")
    y_true_bench = s31_bench['y_true']
    y_s26_bench = s31_bench['y_s26']
    sst_bench = STAGE26_BASELINE['SST']

    oof_res = np.load("data/stage35/stage35_oof_residuals.npz")
    y_s26_train = oof_res['y_s26_train']
    residuals_train = oof_res['residuals']

    blocks = [
        ('Full mmCSM', 'full'),
        ('Graph Only', 'graph'),
        ('Dynamics Only', 'dynamics'),
        ('Network Only', 'network'),
        ('Physicochemical Only', 'physicochemical'),
        ('Graph + Dynamics', 'graph_dynamics'),
        ('Graph + Network', 'graph_network'),
        ('Graph + Physicochemical', 'graph_physicochemical'),
        ('Network + Physicochemical', 'network_physicochemical'),
    ]

    results = []

    for label, block_key in blocks:
        X_tr = get_feature_block(X_train_full, block_key)
        X_bm = get_feature_block(X_bench_full, block_key)
        n_feats = X_tr.shape[1]

        # -------------------------------------------------------------
        # Mode 1: Target A (Predict Raw ΔΔG, centered 0.05 injection)
        # -------------------------------------------------------------
        X_tr_aug, y_tr_aug, _ = augment_features_reverse(X_tr, y_train)
        model_a = MMCSMResidualModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
        model_a.fit(X_tr_aug, y_tr_aug)
        
        pred_bm_raw = model_a.predict(X_bm)
        c_bm_raw = pred_bm_raw - np.mean(pred_bm_raw)
        p_bench_a = y_s26_bench + 0.05 * c_bm_raw
        m_a = compute_metrics(y_true_bench, p_bench_a, sst_bench)

        # -------------------------------------------------------------
        # Mode 2: Target B (Predict Stage 26 Residual directly)
        # -------------------------------------------------------------
        model_b = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
        model_b.fit(X_tr, residuals_train)
        pred_bm_res = model_b.predict(X_bm)
        p_bench_b = y_s26_bench + 0.05 * pred_bm_res
        m_b = compute_metrics(y_true_bench, p_bench_b, sst_bench)

        # Measure orthogonality with Stage 26 benchmark error
        bench_res = y_true_bench - y_s26_bench
        corr_res_a = float(np.corrcoef(c_bm_raw, bench_res)[0, 1]) if np.std(c_bm_raw) > 1e-6 else 0.0
        corr_res_b = float(np.corrcoef(pred_bm_res, bench_res)[0, 1]) if np.std(pred_bm_res) > 1e-6 else 0.0

        results.append({
            'block': label,
            'n_features': n_feats,
            'target_a_sse': m_a['sse'],
            'target_a_r2': m_a['r2'],
            'target_a_delta_sse': m_a['delta_sse'],
            'target_a_corr_res': corr_res_a,
            'target_b_sse': m_b['sse'],
            'target_b_r2': m_b['r2'],
            'target_b_delta_sse': m_b['delta_sse'],
            'target_b_corr_res': corr_res_b,
        })

        print(f"  {label:<26} ({n_feats:2d} feats) | Target A ΔSSE: {m_a['delta_sse']:+7.4f} (r_res: {corr_res_a:+.4f}) | Target B ΔSSE: {m_b['delta_sse']:+7.4f} (r_res: {corr_res_b:+.4f})")

    df_res = pd.DataFrame(results)
    df_res.to_csv("results/stage35/stage35_feature_block_results.csv", index=False)

    print("\nSaved:")
    print("  - results/stage35/stage35_feature_block_results.csv")
    print("\nStep 04 complete.\n")


if __name__ == '__main__':
    main()
