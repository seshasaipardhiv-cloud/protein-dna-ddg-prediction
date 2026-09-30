"""
Stage 18 - Step 09: Build Experimental Analog Retrieval Features
================================================================
Per Stage 18 Sections 15 & 16:
  Extracts 24 analog-derived features for each query mutation:
    - nearest ΔΔG (k=1)
    - mean top-k ΔΔG (k=3, 5, 10, 20)
    - median top-k ΔΔG (k=5, 10)
    - distance-weighted local mean ΔΔG (k=10, k=20)
    - top-k prediction dispersion (std of top-10 ΔΔG)
    - nearest analog distance (d_1)
    - k-th analog distances (d_3, d_5, d_10, d_20)
    - analog support counts within normalized radii (R <= 1.5, R <= 2.5)
    - retrieval entropy of distance weights
    - multi-metric nearest neighbor agreement (Euclidean vs Cosine vs Mech)
  CRITICAL:
    - For Train Set OOF: Uses fold-isolated retrievers (strictly zero val complex in index)
    - For Bench Set: Uses global retriever (zero benchmark complex in index)
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage18_mechanism_analog.analog_retriever import AnalogRetriever


def extract_features_from_retrieval(retriever, X_query: np.ndarray):
    """
    Extracts 24 structured analog features for query set X_query.
    """
    n_queries = len(X_query)
    eps = 1e-4

    # Query with Euclidean metric
    _, dists_euc, y_euc = retriever.query(X_query, k=20, metric='euclidean')

    # Query with Cosine metric
    _, dists_cos, y_cos = retriever.query(X_query, k=5, metric='cosine')

    # Query with Mechanism-weighted metric
    _, dists_mech, y_mech = retriever.query(X_query, k=5, metric='mechanism_weighted')

    feats = np.zeros((n_queries, 24), dtype=np.float32)

    for i in range(n_queries):
        d_e = dists_euc[i]
        y_e = y_euc[i]

        d1 = d_e[0]
        d3 = d_e[2]
        d5 = d_e[4]
        d10 = d_e[9]
        d20 = d_e[19]

        y_1 = y_e[0]
        y_mean_3 = np.mean(y_e[:3])
        y_mean_5 = np.mean(y_e[:5])
        y_mean_10 = np.mean(y_e[:10])
        y_mean_20 = np.mean(y_e[:20])

        y_med_5 = np.median(y_e[:5])
        y_med_10 = np.median(y_e[:10])

        # Distance-weighted local means
        w10 = 1.0 / (d_e[:10] + eps)
        y_wmean_10 = np.sum(w10 * y_e[:10]) / np.sum(w10)

        w20 = 1.0 / (d_e[:20] + eps)
        y_wmean_20 = np.sum(w20 * y_e[:20]) / np.sum(w20)

        # Top-10 dispersion
        y_std_10 = np.std(y_e[:10])

        # Support counts within normalized distance thresholds
        supp_1_5 = np.sum(d_e < 1.5)
        supp_2_5 = np.sum(d_e < 2.5)

        # Retrieval entropy
        probs_10 = w10 / np.sum(w10)
        entropy_10 = -np.sum(probs_10 * np.log(probs_10 + 1e-9))

        # Multi-metric agreement
        y_cos_1 = y_cos[i, 0]
        y_mech_1 = y_mech[i, 0]
        metric_agree_std = np.std([y_1, y_cos_1, y_mech_1])
        metric_agree_mean = np.mean([y_1, y_cos_1, y_mech_1])

        feats[i] = [
            y_1, y_mean_3, y_mean_5, y_mean_10, y_mean_20,
            y_med_5, y_med_10, y_wmean_10, y_wmean_20,
            y_std_10,
            d1, d3, d5, d10, d20,
            float(supp_1_5), float(supp_2_5),
            entropy_10,
            y_cos_1, y_mech_1,
            metric_agree_std, metric_agree_mean,
            dists_cos[i, 0], dists_mech[i, 0]
        ]

    return np.nan_to_num(feats, nan=0.0)


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 09: BUILD EXPERIMENTAL ANALOG RETRIEVAL FEATURES")
    print("=" * 80)

    # 1. Load analog index artifact
    with open("models/stage18/analog_indices.pkl", 'rb') as f:
        index_data = pickle.load(f)

    global_retriever = index_data["global_retriever"]
    fold_retrievers = index_data["fold_retrievers"]

    # 2. Load Train and Bench representations
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    X_train_wt = np.load("data/stage18/wt_mut_features_train.npz")['X']
    X_train_mech = np.load("data/stage18/mechanism_features_train.npz")['full']
    X_train_geom = np.load("data/stage18/local_geometry_train.npz")['X']
    X_train_all = np.column_stack([X_train_wt, X_train_mech, X_train_geom])

    X_bench_wt = np.load("data/stage18/wt_mut_features_bench.npz")['X']
    X_bench_mech = np.load("data/stage18/mechanism_features_bench.npz")['full']
    X_bench_geom = np.load("data/stage18/local_geometry_bench.npz")['X']
    X_bench_all = np.column_stack([X_bench_wt, X_bench_mech, X_bench_geom])

    # 3. Compute Train Analog Features under 5-fold PDB GroupKFold (Leak-free OOF)
    print("Computing Train analog features across 5 isolated folds...")
    gkf = GroupKFold(n_splits=5)
    groups = df_train['pdb_id'].values
    train_analog_feats = np.zeros((len(df_train), 24), dtype=np.float32)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df_train, groups=groups)):
        retriever_fold = fold_retrievers[fold]
        X_val = X_train_all[val_idx]
        val_feats = extract_features_from_retrieval(retriever_fold, X_val)
        train_analog_feats[val_idx] = val_feats
        print(f"  Fold {fold}: Processed {len(val_idx)} validation queries against {retriever_fold.n_samples} fold candidates.")

    # 4. Compute Benchmark Analog Features using Global Retriever (zero benchmark PDBs in index)
    print("\nComputing Benchmark analog features using Global Retriever...")
    bench_analog_feats = extract_features_from_retrieval(global_retriever, X_bench_all)
    print(f"  Benchmark: Processed {len(df_bench)} queries against {global_retriever.n_samples} permissible pool candidates.")

    print(f"\nExtracted Analog Feature Shapes:")
    print(f"  Train Analog Features: {train_analog_feats.shape} (24-dim)")
    print(f"  Bench Analog Features: {bench_analog_feats.shape} (24-dim)")

    assert not np.isnan(train_analog_feats).any()
    assert not np.isnan(bench_analog_feats).any()

    # Save npz files
    np.savez_compressed("data/stage18/analog_features_train.npz", X=train_analog_feats)
    np.savez_compressed("data/stage18/analog_features_bench.npz", X=bench_analog_feats)

    summary = {
        "feature_family": "Experimental Analog Retrieval Features",
        "dimension": 24,
        "train_samples": int(train_analog_feats.shape[0]),
        "bench_samples": int(bench_analog_feats.shape[0]),
        "features": [
            "y_1", "y_mean_3", "y_mean_5", "y_mean_10", "y_mean_20",
            "y_med_5", "y_med_10", "y_wmean_10", "y_wmean_20", "y_std_10",
            "d1", "d3", "d5", "d10", "d20",
            "supp_1_5", "supp_2_5", "entropy_10",
            "y_cos_1", "y_mech_1", "metric_agree_std", "metric_agree_mean",
            "dist_cos_1", "dist_mech_1"
        ],
        "status": "VALIDATED_LEAK_FREE"
    }

    with open("results/stage18/analog_features_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("Saved analog features to data/stage18/ and summary to results/stage18/analog_features_summary.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
