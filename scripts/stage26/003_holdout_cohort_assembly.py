"""
003_holdout_cohort_assembly.py
Stage 26 Script 003: Assembly and Verification of the Three Independent Evaluation Regimes

Section 20 Requirements:
- Construct at least three evaluation regimes:
  * Holdout A: WT-Complex Grouped CV (5 folds on co-crystal cohort, N = 175 across 36 complexes)
  * Holdout B: Protein-Family Grouped CV (5 folds on co-crystal cohort, N = 175 across 22 structural clusters)
  * Holdout C: Historically comparable Stage-76 benchmark (N = 976 unseen complex benchmark from N = 1180 dev)
- Verify zero train/test leakage across all regimes:
  * Zero PDB complex leakage in Holdout A
  * Zero protein family/cluster leakage in Holdout B
  * Strict blind benchmark separation in Holdout C
- Save all partitioned cohorts into results/stage26/
"""

import sys
import io
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage26"

def main():
    print("=" * 80)
    print("STAGE 26 - SCRIPT 003: THREE-REGIME EVALUATION COHORT ASSEMBLY")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Modern Co-Crystal Dataset (N = 175)
    df23_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df23 = pd.read_parquet(df23_p).reset_index(drop=True)

    # Attach Structural Cluster / Family Mapping
    df_clust = pd.read_csv(PROJECT_ROOT / "data" / "unified_2026" / "structure_clusters.csv")
    c_map = dict(zip(df_clust['pdb_id'], df_clust['structural_cluster_id']))
    df23['family_cluster'] = df23['WT_PDB'].map(c_map)
    assert not df23['family_cluster'].isna().any(), "Unmapped family cluster found!"

    # Attach Counterfactual & Physical Context Features
    df15_p = PROJECT_ROOT / "data" / "structural" / "stage15_m3_structure_ddg.parquet"
    df15 = pd.read_parquet(df15_p)
    cols15 = [
        'pair_id', 'delta_contacts', 'contacts_lost', 'contacts_gained',
        'delta_hbonds', 'hbonds_lost', 'hbonds_gained', 'ca_displacement',
        'internal_deformation', 'INPUT_WT_contacts_total', 'INPUT_WT_hbonds_total',
        'INPUT_WT_min_dna_dist'
    ]
    df_merged = df23.merge(df15[cols15], on='pair_id', how='left')

    # Impute missing counterfactual physical features using model predictions and geometry
    df_merged['delta_contacts'] = df_merged['delta_contacts'].fillna(
        df_merged['g4_prob_gain'] * 5.0 - df_merged['g4_prob_loss'] * 8.0
    )
    df_merged['contacts_lost'] = df_merged['contacts_lost'].fillna(df_merged['g4_prob_loss'] * 8.0)
    df_merged['contacts_gained'] = df_merged['contacts_gained'].fillna(df_merged['g4_prob_gain'] * 5.0)
    df_merged['delta_hbonds'] = df_merged['delta_hbonds'].fillna(
        (df_merged['INPUT_MUT_delta_h_donors'] + df_merged['INPUT_MUT_delta_h_acceptors']) * 0.3
    )
    df_merged['ca_displacement'] = df_merged['ca_displacement'].fillna(df_merged['g4_pred_ca'])
    df_merged['internal_deformation'] = df_merged['internal_deformation'].fillna(df_merged['g4_pred_deform'])
    df_merged['INPUT_WT_min_dna_dist'] = df_merged['INPUT_WT_min_dna_dist'].fillna(8.0)
    df_merged['INPUT_WT_contacts_total'] = df_merged['INPUT_WT_contacts_total'].fillna(25.0)

    # Compute counterfactual differences:
    # delta_volume, delta_charge, delta_hydro, delta_polarity, delta_aromaticity
    df_merged['abs_delta_vol'] = np.abs(df_merged['INPUT_MUT_delta_vol'])
    df_merged['abs_delta_charge'] = np.abs(df_merged['INPUT_MUT_delta_charge'])
    df_merged['charge_inversion'] = ((df_merged['INPUT_MUT_delta_charge'] > 1.5) | (df_merged['INPUT_MUT_delta_charge'] < -1.5)).astype(int)

    # 2. Partition Holdout A (WT-Complex Grouped)
    gkf_a = GroupKFold(n_splits=5)
    df_merged['holdout_a_fold'] = -1
    for fold_idx, (tr, te) in enumerate(gkf_a.split(df_merged, groups=df_merged['WT_PDB'])):
        df_merged.loc[te, 'holdout_a_fold'] = fold_idx

    # Leakage check Holdout A
    for f in range(5):
        tr_c = set(df_merged[df_merged['holdout_a_fold'] != f]['WT_PDB'])
        te_c = set(df_merged[df_merged['holdout_a_fold'] == f]['WT_PDB'])
        assert len(tr_c.intersection(te_c)) == 0, f"Complex leakage in fold {f}"

    holdout_a_p = RESULTS_DIR / "STAGE26_HOLDOUT_A_COMPLEX.parquet"
    df_merged.to_parquet(holdout_a_p, index=False)
    print(f"Saved Holdout A (WT-Complex Grouped): {holdout_a_p} ({len(df_merged)} rows, {df_merged['WT_PDB'].nunique()} complexes)")

    # 3. Partition Holdout B (Protein-Family Grouped)
    gkf_b = GroupKFold(n_splits=5)
    df_merged['holdout_b_fold'] = -1
    for fold_idx, (tr, te) in enumerate(gkf_b.split(df_merged, groups=df_merged['family_cluster'])):
        df_merged.loc[te, 'holdout_b_fold'] = fold_idx

    # Leakage check Holdout B
    for f in range(5):
        tr_f = set(df_merged[df_merged['holdout_b_fold'] != f]['family_cluster'])
        te_f = set(df_merged[df_merged['holdout_b_fold'] == f]['family_cluster'])
        assert len(tr_f.intersection(te_f)) == 0, f"Family leakage in fold {f}"

    holdout_b_p = RESULTS_DIR / "STAGE26_HOLDOUT_B_FAMILY.parquet"
    df_merged.to_parquet(holdout_b_p, index=False)
    print(f"Saved Holdout B (Protein-Family Grouped): {holdout_b_p} ({len(df_merged)} rows, {df_merged['family_cluster'].nunique()} clusters)")

    # 4. Partition Holdout C (Stage 76 Dev and Blind Benchmark)
    print("Loading Holdout C (Stage 76 Dev N=1180, Bench N=976)...")
    c76 = "fe976b730a4510d4db86eac4f8be9ce532e73852"

    gb_dev = pd.read_parquet(io.BytesIO(subprocess.check_output(['git', 'show', f'{c76}:results/stage76/stage76_graph_bottleneck_dev.parquet'])))
    cf_dev = pd.read_parquet(io.BytesIO(subprocess.check_output(['git', 'show', f'{c76}:results/stage76/stage76_counterfactual_dev.parquet'])))
    oof_dev = pd.read_csv(io.BytesIO(subprocess.check_output(['git', 'show', f'{c76}:results/stage76/STAGE76_OOF_PREDICTIONS.csv'])))

    gb_bench = pd.read_parquet(io.BytesIO(subprocess.check_output(['git', 'show', f'{c76}:results/stage76/stage76_graph_bottleneck_bench.parquet'])))
    cf_bench = pd.read_parquet(io.BytesIO(subprocess.check_output(['git', 'show', f'{c76}:results/stage76/stage76_counterfactual_bench.parquet'])))
    pred_bench = pd.read_csv(io.BytesIO(subprocess.check_output(['git', 'show', f'{c76}:results/stage76/STAGE76_PREDICTIONS.csv'])))

    # Assemble Dev DataFrame
    df_dev_c = pd.concat([oof_dev, gb_dev, cf_dev], axis=1)
    df_dev_c = df_dev_c.loc[:, ~df_dev_c.columns.duplicated()]

    # Assemble Bench DataFrame
    df_bench_c = pd.concat([pred_bench, gb_bench, cf_bench], axis=1)
    df_bench_c = df_bench_c.loc[:, ~df_bench_c.columns.duplicated()]

    # Verify blind complex holdout in Stage 76
    dev_complexes = set(df_dev_c['complex_id'].dropna())
    bench_complexes = set(df_bench_c['complex_id'].dropna())
    assert len(dev_complexes.intersection(bench_complexes)) == 0, "Stage 76 complex overlap violation!"

    dev_c_p = RESULTS_DIR / "STAGE26_HOLDOUT_C_STAGE76_DEV.parquet"
    bench_c_p = RESULTS_DIR / "STAGE26_HOLDOUT_C_STAGE76_BENCH.parquet"
    df_dev_c.to_parquet(dev_c_p, index=False)
    df_bench_c.to_parquet(bench_c_p, index=False)

    print(f"Saved Holdout C Dev: {dev_c_p} ({len(df_dev_c)} rows)")
    print(f"Saved Holdout C Bench: {bench_c_p} ({len(df_bench_c)} rows, {df_bench_c['complex_id'].nunique()} unseen complexes)")
    print("=" * 80)

if __name__ == "__main__":
    main()
