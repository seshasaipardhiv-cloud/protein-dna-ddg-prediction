"""
001_reconstruct_stage30_master_benchmarks.py
Stage 30 Script 001: Master Dual-Track Benchmark Reconstruction & Clean Feature Manifest

Requirements:
- Reconstruct Track B: Stage-76-Comparable Benchmark Track (N=1180 dev, N=976 bench across 93 unseen complexes)
  * results/stage30/STAGE30_STAGE76_DEV.parquet
  * results/stage30/STAGE30_STAGE76_BENCH.parquet
- Reconstruct Track A: Modern Clean Co-Crystal Cohort (N=175 observations, 112 unique bio mutations)
  * results/stage30/STAGE30_MASTER_DATASET.csv
  * results/stage30/STAGE30_PROVENANCE.csv
- Formulate Clean Feature Manifest:
  * results/stage30/STAGE30_FEATURE_MANIFEST.json
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage30"

def main():
    print("=" * 80)
    print("STAGE 30 - SCRIPT 001: MASTER BENCHMARK RECONSTRUCTION & PROVENANCE")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Track B: Stage-76-Comparable Benchmark
    print("Reconstructing Track B: Stage-76-Comparable Benchmark...")
    dev_c = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_C_STAGE76_DEV.parquet")
    bench_c = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_C_STAGE76_BENCH.parquet")

    track_b_dev_path = RESULTS_DIR / "STAGE30_STAGE76_DEV.parquet"
    track_b_bench_path = RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet"
    dev_c.to_parquet(track_b_dev_path, index=False)
    bench_c.to_parquet(track_b_bench_path, index=False)
    print(f"  Saved Track B Dev: {track_b_dev_path} ({len(dev_c)} rows, {dev_c['complex_id'].nunique()} complexes)")
    print(f"  Saved Track B Bench: {track_b_bench_path} ({len(bench_c)} rows, {bench_c['complex_id'].nunique()} unseen complexes)")

    # 2. Track A: Modern Clean Co-Crystal Cohort
    print("\nReconstructing Track A: Modern Clean Co-Crystal Cohort...")
    df_s28_master = pd.read_csv(PROJECT_ROOT / "results" / "stage28" / "STAGE28_MASTER_DATASET.csv")
    df_s28_feat = pd.read_parquet(PROJECT_ROOT / "results" / "stage28" / "STAGE28_CLEAN_FEATURE_MATRIX.parquet")

    track_a_master_path = RESULTS_DIR / "STAGE30_MASTER_DATASET.csv"
    df_s28_feat.to_csv(track_a_master_path, index=False)
    print(f"  Saved Track A Master Dataset: {track_a_master_path} ({len(df_s28_feat)} rows)")

    # Provenance Table for Track A
    provenance_records = []
    for idx, row in df_s28_master.iterrows():
        provenance_records.append({
            "observation_id": row['observation_id'],
            "pair_id": row['pair_id'],
            "biological_mutation_key": row['biological_mutation_key'],
            "WT_PDB": row['WT_PDB'],
            "MUT_PDB": row['MUT_PDB'],
            "complex_id": row['complex_id'],
            "structural_cluster": row['structural_cluster'],
            "protein_family": row['protein_family'],
            "measured_delta_delta_G": row['measured_delta_delta_G'],
            "units": "kcal/mol",
            "sign_convention": "positive_destabilizing_binding_loss",
            "source_dataset": row['source_dataset'],
            "pmid": row['pmid'],
            "doi": row['doi'],
            "is_symmetric_homodimer_copy": row['is_symmetric_homodimer_copy'],
            "track": "Track_A_Modern_CoCrystal"
        })
    df_prov = pd.DataFrame(provenance_records)
    prov_path = RESULTS_DIR / "STAGE30_PROVENANCE.csv"
    df_prov.to_csv(prov_path, index=False)
    print(f"  Saved Track A Provenance: {prov_path} ({len(df_prov)} records)")

    # 3. Clean Feature Manifest
    s28_manifest = json.load(open(PROJECT_ROOT / "results" / "stage28" / "STAGE28_FEATURE_MANIFEST.json"))

    track_b_features = [
        'burial_score', 'dna_proximity', 'core_bottleneck', 'dna_bottleneck',
        'interface_bottleneck', 'hbond_bottleneck', 'core_dna_disruption',
        'network_propagation', 'composite_bottleneck', 'is_bottleneck_candidate',
        'c_orig', 'delta_c_charge', 'delta_c_packing', 'delta_c_hbond',
        'delta_c_dna', 'delta_c_solvent', 'delta_c_propagation',
        'sum_attribution', 'attribution_gap', 'counterfactual_stability'
    ]

    manifest_30 = {
        "manifest_name": "Stage 30 Persistent Dual-Track Clean Feature Manifest",
        "track_a_modern_cocrystal": {
            "total_features": s28_manifest['total_clean_features'],
            "feature_categories": s28_manifest['feature_categories'],
            "feature_list": s28_manifest['feature_list'],
            "prohibited_features_verified_excluded": s28_manifest['prohibited_features_verified_excluded']
        },
        "track_b_stage76_comparable": {
            "total_features": len(track_b_features),
            "feature_list": track_b_features,
            "prior_stage_anchors": ['y_stage66', 'y_stage73', 'y_stage75', 'y_stage76'],
            "prohibited_features_verified_excluded": [
                "post_mutation_experimental_coordinates", "test_set_future_observations"
            ]
        }
    }

    manifest_path = RESULTS_DIR / "STAGE30_FEATURE_MANIFEST.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_30, f, indent=2)

    print(f"\nSaved STAGE30_FEATURE_MANIFEST.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()
