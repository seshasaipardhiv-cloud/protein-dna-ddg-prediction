"""
Stage 28 - Step 01: Build Bipartite Observation Graph & Replicate Registry
==========================================================================
Ingests 4,425 raw experimental literature observations from:
  data/unified_2026/mutation_observations.parquet
Strictly isolates all 93 benchmark PDB complexes (1,889 benchmark observations excluded).
Constructs the training observation graph on non-benchmark complexes:
  - 1,636 observations for the 850 canonical training mutations across 232 PDBs
  - Analyzes repeated measurement structure (456 single, 394 repeated n >= 2)
  - Computes empirical within-mutation variances and cross-source variances
Outputs:
  data/stage28/observation_graph_data.npz
  results/stage28/stage28_replicate_analysis.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.observation_graph import ObservationGraph

def build_observation_graph():
    print("=" * 80)
    print("STAGE 28 - STEP 01: BUILD OBSERVATION GRAPH & REPLICATE REGISTRY")
    print("=" * 80)

    # 1. Load observations and manifests
    obs_path = "data/unified_2026/mutation_observations.parquet"
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    assert os.path.exists(obs_path), f"Missing {obs_path}"
    assert os.path.exists(bench_path), f"Missing {bench_path}"
    assert os.path.exists(train_path), f"Missing {train_path}"

    df_obs = pd.read_parquet(obs_path)
    df_bench = pd.read_parquet(bench_path)
    df_train = pd.read_parquet(train_path)

    bench_pdbs = set(df_bench['pdb_id'].str.upper().str.strip())
    train_pdbs = set(df_train['pdb_id'].str.upper().str.strip())
    train_keys = set(df_train['canonical_mutation_key'])

    print(f"Total Literature Observations Available: {len(df_obs)}")
    print(f"Frozen Benchmark Complexes to Isolate : {len(bench_pdbs)}")
    print(f"Canonical Training Complexes           : {len(train_pdbs)}")

    # 2. Construct bipartite graph with strict benchmark isolation
    graph = ObservationGraph(df_obs, benchmark_pdbs=bench_pdbs)

    print(f"\nBipartite Graph Isolation Audit:")
    print(f"  Benchmark Observations Isolated : {len(graph.bench_obs_df)} (Excluded from training)")
    print(f"  Training Universe Observations  : {len(graph.train_obs_df)}")
    print(f"  Unique Mutations in Train Graph : {graph.n_mutations}")
    print(f"  Unique Sources in Train Graph   : {graph.n_sources} {graph.unique_sources}")
    print(f"  Unique Assays in Train Graph    : {graph.n_assays} {graph.unique_assays}")

    # Verify zero benchmark overlap
    train_obs_pdbs = set(graph.train_obs_df['pdb_id'])
    assert len(train_obs_pdbs.intersection(bench_pdbs)) == 0, "CRITICAL LEAKAGE: Benchmark PDB in train graph!"

    # 3. Focus on canonical training mutations (850 mutations with 3D structures & Stage 26 representations)
    is_canon_tr = graph.train_obs_df['canonical_mutation_key'].isin(train_keys)
    df_canon_obs = graph.train_obs_df[is_canon_tr].copy().reset_index(drop=True)
    print(f"\nCanonical 850 Training Mutations Observation Breakdown:")
    print(f"  Total Observations for 850 Muts : {len(df_canon_obs)}")
    print(f"  Covered Canonical Mutations     : {df_canon_obs['canonical_mutation_key'].nunique()} / {len(train_keys)}")

    rep_counts = df_canon_obs['canonical_mutation_key'].value_counts()
    n_singles = int((rep_counts == 1).sum())
    n_repeated = int((rep_counts >= 2).sum())
    print(f"  Mutations with n = 1 obs       : {n_singles}")
    print(f"  Mutations with n >= 2 obs      : {n_repeated}")

    # Build replicate summary
    rep_keys = set(rep_counts[rep_counts >= 2].index)
    replicate_records = []
    within_stds = []

    for k in sorted(rep_keys):
        grp = df_canon_obs[df_canon_obs['canonical_mutation_key'] == k]
        vals = grp['y_observed'].values
        n_k = len(vals)
        s_k = float(np.std(vals, ddof=1))
        within_stds.append(s_k)
        replicate_records.append({
            "canonical_mutation_key": k,
            "pdb_id": grp['pdb_id'].iloc[0],
            "n_observations": n_k,
            "sources": ";".join(sorted(grp['source'].unique())),
            "assays": ";".join(sorted(grp['assay'].unique())),
            "empirical_mean": float(np.mean(vals)),
            "empirical_std": s_k,
            "empirical_var": s_k ** 2,
            "min_val": float(np.min(vals)),
            "max_val": float(np.max(vals)),
            "range": float(np.ptp(vals))
        })

    df_rep = pd.DataFrame(replicate_records)
    print(f"\nEmpirical Replicate Variability across {len(df_rep)} Repeated Mutations:")
    print(f"  Mean Empirical SD   : {np.mean(within_stds):.4f} kcal/mol")
    print(f"  Median Empirical SD : {np.median(within_stds):.4f} kcal/mol")
    print(f"  Max Empirical SD    : {np.max(within_stds):.4f} kcal/mol")

    # 4. Save artifacts
    os.makedirs("data/stage28", exist_ok=True)
    os.makedirs("results/stage28", exist_ok=True)

    out_npz = "data/stage28/observation_graph_data.npz"
    np.savez_compressed(
        out_npz,
        canonical_obs_df=df_canon_obs.to_dict(orient='list'),
        train_keys=np.array(sorted(train_keys)),
        unique_sources=np.array(graph.unique_sources),
        unique_assays=np.array(graph.unique_assays),
        n_canonical_obs=len(df_canon_obs),
        n_canonical_muts=len(train_keys),
        n_repeated_muts=n_repeated,
        mean_empirical_std=float(np.mean(within_stds)),
        median_empirical_std=float(np.median(within_stds))
    )

    out_csv = "results/stage28/stage28_replicate_analysis.csv"
    df_rep.to_csv(out_csv, index=False)

    print(f"\nSaved observation graph data to {out_npz}")
    print(f"Saved replicate analysis report to {out_csv}")
    print("Step 01 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_observation_graph()
