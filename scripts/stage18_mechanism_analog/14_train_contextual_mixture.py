"""
Stage 18 - Step 14: Train Contextual Mechanism Gating Mixture
============================================================
Per Stage 18 Section 9:
  Builds a simplex-constrained mechanism gating network:
    w_k(x) >= 0,  sum_k w_k(x) = 1
    y_hat_mech(x) = sum_k w_k(x) * y_hat_k(x)
  The gating network inputs are purely contextual (mutation properties,
  analog support, local geometry, OOD distances), NEVER target values.
  Evaluates:
    - Global simplex NNLS baseline
    - Contextual Softmax Gating Network (conditioned on physical features)
  Produces leak-free OOF predictions and benchmark predictions.
  Saves models and weights to models/stage18/ and results/stage18/.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def solve_simplex_weights(P, y):
    """Solves non-negative least squares on simplex sum(w)=1, w>=0."""
    n_models = P.shape[1]
    w0 = np.ones(n_models) / n_models

    def loss(w):
        return np.mean((y - np.dot(P, w)) ** 2)

    bounds = [(0.0, 1.0) for _ in range(n_models)]
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    res = minimize(loss, w0, method='SLSQP', bounds=bounds, constraints=cons)
    w = res.x
    w = np.clip(w, 0.0, 1.0)
    return w / np.sum(w)


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 14: TRAIN CONTEXTUAL MECHANISM GATING MIXTURE")
    print("=" * 80)

    # 1. Load Data
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_train = df_train['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float32)

    spec_data = np.load("data/stage18/mechanism_specialist_predictions.npz")
    oof_preds = spec_data['oof_preds']     # (850, 8)
    bench_preds = spec_data['bench_preds'] # (976, 8)
    channels_list = spec_data['channel_names']

    # Context features for gating network
    train_wt = np.load("data/stage18/wt_mut_features_train.npz")['X']
    bench_wt = np.load("data/stage18/wt_mut_features_bench.npz")['X']

    train_geom = np.load("data/stage18/local_geometry_train.npz")['X']
    bench_geom = np.load("data/stage18/local_geometry_bench.npz")['X']

    train_analog = np.load("data/stage18/analog_features_train.npz")['X']
    bench_analog = np.load("data/stage18/analog_features_bench.npz")['X']

    # Compact context representation for router (32 dims)
    X_context_tr = np.column_stack([train_wt[:, :16], train_geom[:, :8], train_analog[:, [10, 15, 16, 17, 20, 21, 22, 23]]])
    X_context_bm = np.column_stack([bench_wt[:, :16], bench_geom[:, :8], bench_analog[:, [10, 15, 16, 17, 20, 21, 22, 23]]])

    # 2. Global Simplex NNLS Baseline
    w_global = solve_simplex_weights(oof_preds, y_train)
    print("Global Simplex Mechanism Weights:")
    for ch, w in zip(channels_list, w_global):
        print(f"  {ch:<16}: {w:6.2%}")

    oof_global = np.dot(oof_preds, w_global)
    bench_global = np.dot(bench_preds, w_global)

    # 3. Contextual Gating Network under 5-Fold PDB GroupKFold
    gkf = GroupKFold(n_splits=5)
    groups = df_train['pdb_id'].values

    oof_context_pred = np.zeros(len(df_train), dtype=np.float32)
    bench_context_pred = np.zeros(len(df_bench), dtype=np.float32)
    oof_weights = np.zeros((len(df_train), 8), dtype=np.float32)
    bench_weights = np.zeros((len(df_bench), 8), dtype=np.float32)

    fold_routers = []

    for fold, (t_idx, v_idx) in enumerate(gkf.split(df_train, groups=groups)):
        # Train fold router
        # Target for router: squared error of each specialist on training fold
        sq_errs = (oof_preds[t_idx] - y_train[t_idx, None]) ** 2 # (N_t, 8)
        # Optimal sample-level weights (inverse error softmax)
        sample_opt_w = np.exp(-1.5 * sq_errs)
        sample_opt_w = sample_opt_w / np.sum(sample_opt_w, axis=1, keepdims=True)

        router = Ridge(alpha=5.0, random_state=42)
        router.fit(X_context_tr[t_idx], sample_opt_w)

        # Predict logits for validation fold
        val_w = router.predict(X_context_tr[v_idx])
        val_w = np.clip(val_w, 0.0, None)
        val_w = val_w / (np.sum(val_w, axis=1, keepdims=True) + 1e-6)
        oof_weights[v_idx] = val_w
        oof_context_pred[v_idx] = np.sum(val_w * oof_preds[v_idx], axis=1)

        # Predict logits for bench
        bm_w = router.predict(X_context_bm)
        bm_w = np.clip(bm_w, 0.0, None)
        bm_w = bm_w / (np.sum(bm_w, axis=1, keepdims=True) + 1e-6)
        bench_weights += bm_w / 5.0
        bench_context_pred += np.sum(bm_w * bench_preds, axis=1) / 5.0

        fold_routers.append(router)

    # Metrics
    oof_r = float(np.corrcoef(y_train, oof_context_pred)[0, 1])
    oof_mae = float(np.mean(np.abs(y_train - oof_context_pred)))

    bm_r = float(np.corrcoef(y_bench, bench_context_pred)[0, 1])
    bm_mae = float(np.mean(np.abs(y_bench - bench_context_pred)))
    bm_sse = float(np.sum((y_bench - bench_context_pred) ** 2))
    bm_r2 = 1.0 - (bm_sse / 1444.0118)

    print(f"\nContextual Mechanism Mixture Performance:")
    print(f"  OOF:   r={oof_r:+.4f}, MAE={oof_mae:.4f}")
    print(f"  Bench: R²={bm_r2:+.4f}, r={bm_r:+.4f}, MAE={bm_mae:.4f}, SSE={bm_sse:.4f}")

    # Save artifact
    np.savez_compressed(
        "data/stage18/mechanism_mixture_predictions.npz",
        oof_pred=oof_context_pred,
        bench_pred=bench_context_pred,
        oof_weights=oof_weights,
        bench_weights=bench_weights,
        global_weights=w_global
    )

    with open("models/stage18/gating_network.pkl", 'wb') as f:
        pickle.dump({
            "global_weights": w_global,
            "fold_routers": fold_routers,
            "channels": channels_list
        }, f)

    summary = {
        "global_simplex_weights": {ch: round(float(w), 4) for ch, w in zip(channels_list, w_global)},
        "oof_r": round(oof_r, 4),
        "oof_mae": round(oof_mae, 4),
        "bench_r2": round(bm_r2, 4),
        "bench_r": round(bm_r, 4),
        "bench_mae": round(bm_mae, 4),
        "bench_sse": round(bm_sse, 4)
    }

    with open("results/stage18/mechanism_mixture_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Saved gating network to models/stage18/ and summary to results/stage18/mechanism_mixture_summary.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
