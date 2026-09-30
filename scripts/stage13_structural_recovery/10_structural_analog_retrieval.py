"""
Stage 13 - Step 10: Structural Analog Retrieval
================================================
Per Stage 13 Mission:
  - Retrieves training-only neighbors using the 59-dim physical structural fingerprint:
      * Mutation-centered geometry
      * WT->MUT contact deltas
      * Interface geometry & Coulombic electrostatics
  - Strict leakage control:
      * Benchmark labels NEVER enter the retrieval index
      * Cross-validation retrieval enforces Leave-Complex-Out (same PDB forbidden)
  - Outputs:
      results/stage13/structural_analog_predictions.parquet
      results/stage13/analog_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 10: STRUCTURAL ANALOG RETRIEVAL")
    print("=" * 80)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bm['normalized_ddg_median'].values.astype(np.float32)
    pdbs_tr = df_tr['pdb_id'].values

    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")
    dna_tr = np.load("data/stage13/dna_structural_delta_train.npy")
    dna_bm = np.load("data/stage13/dna_structural_delta_bench.npy")
    if_tr = np.load("data/stage13/interface_structural_delta_train.npy")
    if_bm = np.load("data/stage13/interface_structural_delta_bench.npy")

    X_train_raw = np.hstack([prot_tr, dna_tr, if_tr])
    X_bench_raw = np.hstack([prot_bm, dna_bm, if_bm])

    # Normalize fingerprint using training set statistics only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_bench = scaler.transform(X_bench_raw)

    # ── 2. OOF Retrieval on Training Set (PDB Complex Isolation) ──────────────
    print("Computing OOF structural analog predictions (cross-PDB isolation)...")
    k = 5
    oof_analog = np.zeros(len(y_train), dtype=np.float32)

    for i in range(len(y_train)):
        pdb_i = pdbs_tr[i]
        # Valid candidate neighbors: all training samples from DIFFERENT PDBs
        mask_diff_pdb = (pdbs_tr != pdb_i)
        cand_indices = np.where(mask_diff_pdb)[0]

        X_cand = X_train[cand_indices]
        y_cand = y_train[cand_indices]

        # Fit KNN on candidates
        knn = NearestNeighbors(n_neighbors=k, metric='cosine')
        knn.fit(X_cand)
        dists, indices = knn.kneighbors(X_train[i:i+1])

        dists = dists[0]
        nbr_y = y_cand[indices[0]]

        # Distance weights: inverse distance with epsilon
        weights = 1.0 / (dists + 1e-4)
        weights /= weights.sum()

        oof_analog[i] = np.sum(weights * nbr_y)

    m_oof = compute_metrics(y_train, oof_analog)
    print(f"  OOF Analog Retrieval: R²={m_oof['R2']:.4f}, r={m_oof['r']:.4f}")

    # ── 3. Benchmark Retrieval from Full Training Index ───────────────────────
    print("Computing Benchmark structural analog predictions (Training Index ONLY)...")
    knn_full = NearestNeighbors(n_neighbors=k, metric='cosine')
    knn_full.fit(X_train)

    dists_bm, indices_bm = knn_full.kneighbors(X_bench)
    bench_analog = np.zeros(len(y_bench), dtype=np.float32)

    for j in range(len(y_bench)):
        dists = dists_bm[j]
        nbr_y = y_train[indices_bm[j]]
        weights = 1.0 / (dists + 1e-4)
        weights /= weights.sum()
        bench_analog[j] = np.sum(weights * nbr_y)

    m_bm = compute_metrics(y_bench, bench_analog)
    print(f"  Benchmark Analog Retrieval: R²={m_bm['R2']:.4f}, r={m_bm['r']:.4f}")

    # ── 4. Save Outputs ───────────────────────────────────────────────────────
    df_analog_out = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'],
        'y_true': y_bench,
        'analog_pred': bench_analog,
        'mean_neighbor_dist': dists_bm.mean(axis=1),
    })

    df_analog_oof = pd.DataFrame({
        'mutation_id': df_tr['mutation_id'],
        'y_true': y_train,
        'analog_pred': oof_analog,
    })

    out_bm_path = "results/stage13/structural_analog_predictions.parquet"
    out_oof_path = "results/stage13/structural_analog_oof_predictions.parquet"
    df_analog_out.to_parquet(out_bm_path, index=False)
    df_analog_oof.to_parquet(out_oof_path, index=False)

    summary = {
        "k_neighbors": k,
        "metric": "cosine_on_standardized_structural_fingerprint",
        "leakage_control": "train_only_index, benchmark_labels_zero_access",
        "oof_metrics": {"R2": round(float(m_oof['R2']), 4), "r": round(float(m_oof['r']), 4)},
        "bench_metrics": {"R2": round(float(m_bm['R2']), 4), "r": round(float(m_bm['r']), 4)},
    }
    with open("results/stage13/analog_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Analog predictions to:\n  {out_bm_path}\n  {out_oof_path}")
    print("=" * 80)
    print("STAGE 13 - STEP 10 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
