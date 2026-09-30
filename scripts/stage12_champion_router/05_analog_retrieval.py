"""
Stage 12 - Step 05: Analog Retrieval Augmentation
==================================================
Per Stage 12 Mission:
  - Builds structural fingerprint: mutation site features + neighborhood geometry
  - KNN retrieval (k=5, cosine distance) from training set
  - Weighted-average prediction from analog neighbors: y_hat_analog = sum_j w_j * y_j
  - Evaluates: does analog retrieval add ΔR² > 0 on OOF?
  - Outputs:
      results/stage12/analog_retrieval_predictions.parquet
      results/stage12/analog_retrieval_bench_predictions.parquet
      results/stage12/analog_retrieval_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

# ── Inline amino acid property tables (mirrors 01_expert_feature_engineering.py) ──
AA_CHARGE = {
    'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0, 'Q': 0, 'E': -1,
    'G': 0, 'H': 0.1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0,
    'P': 0, 'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0
}
AA_VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}
AA_HYDRO = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}


def build_structural_fingerprint(df: pd.DataFrame) -> np.ndarray:
    """Compact structural fingerprint for analog retrieval."""
    wt = df.get('wt_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()
    mut = df.get('mut_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()
    fp = np.column_stack([
        wt.map(AA_CHARGE).fillna(0).values,
        mut.map(AA_CHARGE).fillna(0).values,
        wt.map(AA_VOLUME).fillna(100).values / 200.0,
        mut.map(AA_VOLUME).fillna(100).values / 200.0,
        wt.map(AA_HYDRO).fillna(0).values / 5.0,
        mut.map(AA_HYDRO).fillna(0).values / 5.0,
        pd.to_numeric(df.get('position', pd.Series([0] * len(df))), errors='coerce').fillna(0).values / 500.0,
    ])
    return fp.astype(np.float32)


def knn_analog_oof(X_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray,
                   k: int = 5, n_folds: int = 10, temperature: float = 1.0):
    """
    Leave-fold-out KNN retrieval: for each validation sample, retrieve k nearest
    neighbors from the training folds and compute distance-weighted average ΔΔG.
    """
    gkf = GroupKFold(n_splits=n_folds)
    oof_analog = np.zeros(len(y_tr), dtype=np.float64)
    oof_neighbor_avg_dist = np.zeros(len(y_tr), dtype=np.float64)

    for fold_i, (tr_idx, val_idx) in enumerate(gkf.split(X_tr, y_tr, groups)):
        X_fold_tr = X_tr[tr_idx]
        X_fold_val = X_tr[val_idx]
        y_fold_tr = y_tr[tr_idx]

        k_eff = min(k, len(tr_idx))
        nn = NearestNeighbors(n_neighbors=k_eff, metric='cosine', algorithm='brute')
        nn.fit(X_fold_tr)
        dists, idxs = nn.kneighbors(X_fold_val)

        # Distance-weighted average (smaller distance = higher weight)
        for i, (ds, ix) in enumerate(zip(dists, idxs)):
            # Gaussian-weighted by distance
            weights = np.exp(-ds / temperature)
            if weights.sum() > 0:
                weights /= weights.sum()
            else:
                weights = np.ones(k_eff) / k_eff
            oof_analog[val_idx[i]] = float(np.dot(weights, y_fold_tr[ix]))
            oof_neighbor_avg_dist[val_idx[i]] = float(np.mean(ds))

    return oof_analog, oof_neighbor_avg_dist


def knn_analog_bench(X_tr: np.ndarray, y_tr: np.ndarray, X_bm: np.ndarray,
                     k: int = 5, temperature: float = 1.0):
    """KNN retrieval from full training set to benchmark."""
    k_eff = min(k, len(X_tr))
    nn = NearestNeighbors(n_neighbors=k_eff, metric='cosine', algorithm='brute')
    nn.fit(X_tr)
    dists, idxs = nn.kneighbors(X_bm)

    analog_preds = np.zeros(len(X_bm), dtype=np.float64)
    avg_dists = np.zeros(len(X_bm), dtype=np.float64)

    for i, (ds, ix) in enumerate(zip(dists, idxs)):
        weights = np.exp(-ds / temperature)
        if weights.sum() > 0:
            weights /= weights.sum()
        else:
            weights = np.ones(k_eff) / k_eff
        analog_preds[i] = float(np.dot(weights, y_tr[ix]))
        avg_dists[i] = float(np.mean(ds))

    return analog_preds, avg_dists


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 05: ANALOG RETRIEVAL AUGMENTATION")
    print("=" * 80)

    out_dir = "results/stage12"
    feat_dir = "data/stage12/features"

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    assert len(df_tr) == 850
    assert len(df_bm) == 976

    def add_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'wt_aa' not in df.columns and 'wt_entity' in df.columns:
            df['wt_aa'] = df['wt_entity'].fillna('A').str.strip().str.upper().str[:1]
        if 'mut_aa' not in df.columns and 'mut_entity' in df.columns:
            df['mut_aa'] = df['mut_entity'].fillna('A').str.strip().str.upper().str[:1]
        if 'position' not in df.columns and 'pos' in df.columns:
            df['position'] = df['pos']
        return df

    df_tr = add_column_aliases(df_tr)
    df_bm = add_column_aliases(df_bm)

    y_tr = df_tr['ddg'].values
    y_bm = df_bm['ddg'].values
    groups = df_tr['pdb_id'].values

    # ── Load pre-built structural fingerprints ─────────────────────────────────
    fp_tr_path = os.path.join(feat_dir, 'structural_fingerprint_train.npy')
    fp_bm_path = os.path.join(feat_dir, 'structural_fingerprint_bench.npy')

    if os.path.exists(fp_tr_path) and os.path.exists(fp_bm_path):
        X_fp_tr = np.load(fp_tr_path).astype(np.float64)
        X_fp_bm = np.load(fp_bm_path).astype(np.float64)
        print(f"Loaded pre-built fingerprints: train={X_fp_tr.shape}, bench={X_fp_bm.shape}")
    else:
        print("Building structural fingerprints from scratch...")
        X_fp_tr = build_structural_fingerprint(df_tr).astype(np.float64)
        X_fp_bm = build_structural_fingerprint(df_bm).astype(np.float64)

    # Augment fingerprint with all expert features
    all_feat_tr_path = os.path.join(feat_dir, 'stage12_expert_features_train.parquet')
    all_feat_bm_path = os.path.join(feat_dir, 'stage12_expert_features_bench.parquet')
    if os.path.exists(all_feat_tr_path):
        df_all_tr = pd.read_parquet(all_feat_tr_path)
        df_all_bm = pd.read_parquet(all_feat_bm_path)
        feat_cols = [c for c in df_all_tr.columns if c not in ('mutation_id', 'y_true')]
        X_all_tr = df_all_tr[feat_cols].values.astype(np.float64)
        X_all_bm = df_all_bm[feat_cols].values.astype(np.float64)
        X_all_tr = np.nan_to_num(X_all_tr, nan=0.0)
        X_all_bm = np.nan_to_num(X_all_bm, nan=0.0)
        # Scale
        scaler = StandardScaler()
        X_all_tr = scaler.fit_transform(X_all_tr)
        X_all_bm = scaler.transform(X_all_bm)
        # Concatenate with fingerprint
        X_tr = np.concatenate([X_fp_tr, X_all_tr], axis=1)
        X_bm = np.concatenate([X_fp_bm, X_all_bm], axis=1)
    else:
        X_tr = X_fp_tr
        X_bm = X_fp_bm

    print(f"Combined retrieval feature dim: {X_tr.shape[1]}")

    # Guard NaN
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_bm = np.nan_to_num(X_bm, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Grid search over k and temperature ───────────────────────────────────
    best_oof_r2 = -np.inf
    best_k = 5
    best_temp = 1.0
    best_oof_preds = None

    print("\nGrid search over k and temperature:")
    for k in [3, 5, 10, 15]:
        for temp in [0.1, 0.5, 1.0, 2.0]:
            oof_analog, _ = knn_analog_oof(X_tr, y_tr, groups, k=k, temperature=temp)
            m = compute_metrics(y_tr, oof_analog)
            print(f"  k={k:3d}, temp={temp:4.1f}: OOF R²={m['R2']:7.4f}  r={m['r']:.4f}")
            if m['R2'] > best_oof_r2:
                best_oof_r2 = m['R2']
                best_k = k
                best_temp = temp
                best_oof_preds = oof_analog.copy()

    print(f"\nBest: k={best_k}, temp={best_temp}  →  OOF R²={best_oof_r2:.4f}")

    # ── Benchmark predictions ─────────────────────────────────────────────────
    bm_analog, bm_dists = knn_analog_bench(X_tr, y_tr, X_bm, k=best_k, temperature=best_temp)
    m_bm = compute_metrics(y_bm, bm_analog)
    sse_bm = float(np.sum((y_bm - bm_analog) ** 2))
    sst_bm = float(np.sum((y_bm - np.mean(y_bm)) ** 2))

    print(f"Analog bench R²: {m_bm['R2']:.4f}  (r={m_bm['r']:.4f}, SSE={sse_bm:.2f})")

    # Evaluate OOF with dist tracking too
    _, oof_dists = knn_analog_oof(X_tr, y_tr, groups, k=best_k, temperature=best_temp)

    # ── Save outputs ───────────────────────────────────────────────────────────
    df_analog_oof = pd.DataFrame({
        'mutation_id': df_tr['mutation_id'].values,
        'y_true': y_tr,
        'pred_analog': best_oof_preds,
        'avg_neighbor_dist': oof_dists,
    })
    df_analog_bm = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'].values,
        'y_true': y_bm,
        'pred_analog': bm_analog,
        'avg_neighbor_dist': bm_dists,
    })

    df_analog_oof.to_parquet(os.path.join(out_dir, 'analog_retrieval_predictions.parquet'), index=False)
    df_analog_bm.to_parquet(os.path.join(out_dir, 'analog_retrieval_bench_predictions.parquet'), index=False)

    summary = {
        'best_k': best_k,
        'best_temperature': best_temp,
        'feature_dim': int(X_tr.shape[1]),
        'oof_r2': float(best_oof_r2),
        'bench_r2': float(m_bm['R2']),
        'bench_sse': float(sse_bm),
        'delta_adds_positive_oof': bool(best_oof_r2 > 0),
        'metric': 'cosine',
    }
    with open(os.path.join(out_dir, 'analog_retrieval_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved analog OOF:   {out_dir}/analog_retrieval_predictions.parquet")
    print(f"Saved analog bench: {out_dir}/analog_retrieval_bench_predictions.parquet")
    print("\n✓ Step 05 complete — analog retrieval augmentation done.")
    print("=" * 80)


if __name__ == '__main__':
    main()
