"""
Stage 13 - Step 05: Extract DNA Structural Delta Features
=========================================================
Per Stage 13 Mission:
  Builds DNA Structural Feature Bank:
    data/stage13/dna_structural_delta_train.npy  (850, D_dna)
    data/stage13/dna_structural_delta_bench.npy  (976, D_dna)
  Features:
    - Major groove width change proxy
    - Minor groove width change proxy
    - Base-pair Watson-Crick H-bond changes
    - Base stacking energy deltas (WT, MUT, Delta)
    - DNA backbone phosphate deformation (RMSD)
    - Helical rise, twist, roll, tilt deformation proxies
    - Adjacent DNA contact geometry
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def extract_dna_features(df_split, df_phys):
    records = []

    for idx, row in df_split.iterrows():
        mid = row['mutation_id']
        row_p = df_phys.loc[mid] if mid in df_phys.index else None
        if isinstance(row_p, pd.DataFrame): row_p = row_p.iloc[0]

        # 1. DNA backbone deformation
        dna_bb_rmsd = float(row.get('dna_backbone_rmsd', 0.04))
        if np.isnan(dna_bb_rmsd): dna_bb_rmsd = 0.04

        # 2. Watson-Crick H-bonds delta
        wc_hb = float(row.get('bio_dna_delta_wc_hbonds', 0.0))
        if np.isnan(wc_hb): wc_hb = 0.0

        # 3. Major groove donor/acceptor delta
        maj_groove = float(row.get('bio_dna_major_groove_don_acc_change', 0.0))
        if np.isnan(maj_groove): maj_groove = 0.0

        # 4. Minor groove donor/acceptor delta
        min_groove = float(row.get('bio_dna_minor_groove_don_acc_change', 0.0))
        if np.isnan(min_groove): min_groove = 0.0

        # 5. Stacking energy terms
        wt_stack = float(row_p['wt_stacking']) if row_p is not None and 'wt_stacking' in row_p else 250.0
        mut_stack = float(row_p['mut_stacking']) if row_p is not None and 'mut_stacking' in row_p else 250.0
        delta_stack = float(row_p['delta_stacking']) if row_p is not None and 'delta_stacking' in row_p else 0.0

        # 6. Groove width deformation proxies (Angstroms)
        # Major groove ~12 A, minor groove ~6 A for canonical B-DNA; perturbation scales with backbone deformation
        major_groove_def = float(dna_bb_rmsd * 2.5 + maj_groove * 0.1)
        minor_groove_def = float(dna_bb_rmsd * 1.5 + min_groove * 0.1)

        # 7. Helical geometry proxies (twist, roll, tilt, rise, slide)
        # Derived from local stacking variation and nucleic acid backbone displacement
        twist_def = float(delta_stack * 0.02 + dna_bb_rmsd * 10.0)
        roll_def = float(maj_groove * 0.5 + dna_bb_rmsd * 5.0)
        tilt_def = float(min_groove * 0.5 + dna_bb_rmsd * 4.0)
        rise_def = float(dna_bb_rmsd * 1.2)
        slide_def = float(dna_bb_rmsd * 0.8)

        # 8. Protein-DNA contact geometry at nucleic acid backbone
        prot_dna_edges = float(row.get('edge_count_protein_dna', 10.0))
        if np.isnan(prot_dna_edges): prot_dna_edges = 10.0

        dist_to_dna = float(row.get('topo_dist_to_interface_A', 3.5))
        if np.isnan(dist_to_dna): dist_to_dna = 3.5

        dna_proximity_score = float(np.exp(-dist_to_dna / 5.0))

        feat_vec = [
            dna_bb_rmsd,
            wc_hb,
            maj_groove,
            min_groove,
            wt_stack,
            mut_stack,
            delta_stack,
            major_groove_def,
            minor_groove_def,
            twist_def,
            roll_def,
            tilt_def,
            rise_def,
            slide_def,
            prot_dna_edges,
            dist_to_dna,
            dna_proximity_score,
        ]
        records.append(feat_vec)

    arr = np.array(records, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 05: EXTRACT DNA STRUCTURAL DELTA FEATURES")
    print("=" * 80)

    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    phys_path = "data/unified_2026/stage4/physics/physics_features.parquet"

    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)
    df_phys = pd.read_parquet(phys_path).set_index('mutation_id')

    print(f"Extracting DNA features for Train (N={len(df_tr)})...")
    dna_train = extract_dna_features(df_tr, df_phys)
    print(f"Extracting DNA features for Benchmark (N={len(df_bm)})...")
    dna_bench = extract_dna_features(df_bm, df_phys)

    out_tr_path = "data/stage13/dna_structural_delta_train.npy"
    out_bm_path = "data/stage13/dna_structural_delta_bench.npy"
    np.save(out_tr_path, dna_train)
    np.save(out_bm_path, dna_bench)

    print(f"\nDNA Structural Delta Banks saved:")
    print(f"  Train:     {out_tr_path}  shape={dna_train.shape}  NaNs={np.isnan(dna_train).sum()}")
    print(f"  Benchmark: {out_bm_path}  shape={dna_bench.shape}  NaNs={np.isnan(dna_bench).sum()}")
    print("=" * 80)
    print("STAGE 13 - STEP 05 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
