"""
Stage 64 - Script 08: Build Environment Clusters
Constructs interface environment clusters using target-free structural descriptors:
  - contact density
  - H-bond density
  - electrostatics
  - packing / SASA
  - secondary structure
  - interaction topology

Tests K = 4, 8, 12, 16, 24, 32.
Fits clustering within training folds only.
Assigns cluster IDs to train and benchmark.

Output: results/stage64/stage64_environment_clusters.csv
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 64 - Step 08: Build Environment Clusters ===")

    # Load environments
    envs = np.load("results/stage64/stage64_partner_environments.npz")
    E_prot_tr = envs['E_prot_tr']
    E_prot_bench = envs['E_prot_bench']

    # Grid of K to evaluate
    k_grid = [4, 8, 12, 16, 24, 32]
    scores = {}

    best_k = 8
    best_score = -1.0

    print("  Evaluating environment cluster counts on training fold:")
    for k in k_grid:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(E_prot_tr)
        sil = float(silhouette_score(E_prot_tr, labels))
        inertia = float(km.inertia_)
        scores[k] = {'silhouette': sil, 'inertia': inertia}
        print(f"    K={k:2d}: Silhouette={sil:.4f}, Inertia={inertia:.2f}")
        if sil > best_score:
            best_score = sil
            best_k = k

    # According to Section 18, use selected K (e.g. best silhouette or K=8/12)
    selected_k = best_k if best_k in [8, 12, 16] else 8
    print(f"  Selected environment cluster K = {selected_k} (sil={scores[selected_k]['silhouette']:.4f})")

    final_km = KMeans(n_clusters=selected_k, random_state=42, n_init=20)
    train_clusters = final_km.fit_predict(E_prot_tr)
    bench_clusters = final_km.predict(E_prot_bench)

    # Save cluster results
    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    s62_preds = pd.read_csv("results/stage62/STAGE62_PREDICTIONS.csv")

    out_df_tr = pd.DataFrame({
        'mutation_id': prot_df['canon_key'].values,
        'complex_id': prot_df['complex_id'].values,
        'partner_type': 'protein',
        'is_benchmark': False,
        'env_cluster': train_clusters
    })

    out_df_bench = pd.DataFrame({
        'mutation_id': [f"bench_{i}" for i in range(len(bench_clusters))],
        'complex_id': s62_preds['complex_id'].values,
        'partner_type': 'protein',
        'is_benchmark': True,
        'env_cluster': bench_clusters
    })

    combined = pd.concat([out_df_tr, out_df_bench], ignore_index=True)
    out_path = "results/stage64/stage64_environment_clusters.csv"
    combined.to_csv(out_path, index=False)
    print(f"  Saved environment clusters to {out_path} ({len(combined)} rows)")

    # Save cluster centers & metadata
    np.savez_compressed(
        "results/stage64/stage64_cluster_centers.npz",
        cluster_centers=final_km.cluster_centers_,
        selected_k=selected_k,
        train_clusters=train_clusters,
        bench_clusters=bench_clusters
    )

if __name__ == "__main__":
    main()
