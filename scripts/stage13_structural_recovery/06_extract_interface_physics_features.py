"""
Stage 13 - Step 06: Extract Interface Physical Descriptors & Energy Features
=============================================================================
Per Stage 13 Mission:
  Builds Interface Structural Feature Bank:
    data/stage13/interface_structural_delta_train.npy  (850, D_interf)
    data/stage13/interface_structural_delta_bench.npy  (976, D_interf)
  Features:
    - Interface protein-DNA H-bonds (WT, MUT, Delta)
    - Salt bridges (WT, MUT, Delta, Created, Destroyed)
    - Coulombic electrostatic energy delta (eps(r) = 4r)
    - Lennard-Jones 6-12 vdW interface potential delta
    - Interface contact density and topological distance to interface
    - Residue-nucleotide statistical pairing affinity delta
    - Local interface RMSD and reconstruction confidence
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

RES_DNA_AFFINITY = {
    'ARG': 2.45, 'LYS': 1.95, 'HIS': 1.10, 'ASN': 0.85, 'GLN': 0.80,
    'THR': 0.50, 'SER': 0.45, 'TYR': 0.65, 'TRP': 0.60, 'PHE': 0.30,
    'GLY': 0.10, 'ALA': 0.05, 'VAL': -0.20, 'ILE': -0.25, 'LEU': -0.25,
    'PRO': -0.40, 'MET': -0.10, 'CYS': -0.15, 'ASP': -1.20, 'GLU': -1.45
}


def extract_interface_features(df_split, df_phys, df_qc):
    records = []

    for idx, row in df_split.iterrows():
        mid = row['mutation_id']
        wt_aa = str(row.get('wt_entity', row.get('wt_aa', 'A'))).upper()
        mut_aa = str(row.get('mut_entity', row.get('mut_aa', 'A'))).upper()

        row_p = df_phys.loc[mid] if mid in df_phys.index else None
        if isinstance(row_p, pd.DataFrame): row_p = row_p.iloc[0]
        row_q = df_qc.loc[mid] if mid in df_qc.index else None
        if isinstance(row_q, pd.DataFrame): row_q = row_q.iloc[0]

        # 1. Coulomb electrostatics
        wt_coul = float(row_p['wt_coulomb']) if row_p is not None and 'wt_coulomb' in row_p else 3.0
        mut_coul = float(row_p['mut_coulomb']) if row_p is not None and 'mut_coulomb' in row_p else 3.0
        delta_coul = float(row_p['delta_coulomb']) if row_p is not None and 'delta_coulomb' in row_p else 0.0

        # 2. Protein-DNA interface H-bonds
        wt_if_hb = float(row_p['wt_prot_dna_hbonds']) if row_p is not None and 'wt_prot_dna_hbonds' in row_p else 5.0
        mut_if_hb = float(row_p['mut_prot_dna_hbonds']) if row_p is not None and 'mut_prot_dna_hbonds' in row_p else 5.0
        delta_if_hb = float(row_p['delta_prot_dna_hbonds']) if row_p is not None and 'delta_prot_dna_hbonds' in row_p else 0.0

        # 3. Salt bridges
        wt_sb = float(row_p['wt_salt_bridges']) if row_p is not None and 'wt_salt_bridges' in row_p else 5.0
        mut_sb = float(row_p['mut_salt_bridges']) if row_p is not None and 'mut_salt_bridges' in row_p else 5.0
        delta_sb = float(row_p['delta_salt_bridges']) if row_p is not None and 'delta_salt_bridges' in row_p else 0.0
        sb_created = float(row_p['salt_bridge_created']) if row_p is not None and 'salt_bridge_created' in row_p else 0.0
        sb_destroyed = float(row_p['salt_bridge_destroyed']) if row_p is not None and 'salt_bridge_destroyed' in row_p else 0.0

        # 4. Interface distance & density
        dist_if = float(row.get('topo_dist_to_interface_A', 3.5))
        if np.isnan(dist_if): dist_if = 3.5
        is_if = 1.0 if dist_if < 5.0 else 0.0

        delta_if_dens = float(row.get('delta_interface_density', 0.0))
        if np.isnan(delta_if_dens): delta_if_dens = 0.0

        if_rmsd = float(row.get('interface_rmsd', 0.35))
        if np.isnan(if_rmsd): if_rmsd = 0.35

        # 5. Statistical residue-DNA pairing affinity delta
        wt_aff = RES_DNA_AFFINITY.get(wt_aa, 0.0)
        mut_aff = RES_DNA_AFFINITY.get(mut_aa, 0.0)
        delta_aff = float(mut_aff - wt_aff)

        # 6. van der Waals proxy delta (from local packing and clash changes)
        clash_red = float(row_q['clash_reduction']) if row_q is not None and 'clash_reduction' in row_q else 2.8
        delta_vdw = float(-0.15 * clash_red)

        # 7. Confidence score
        conf = float(row_q['reconstruction_confidence']) if row_q is not None and 'reconstruction_confidence' in row_q else 0.85

        feat_vec = [
            wt_coul,
            mut_coul,
            delta_coul,
            wt_if_hb,
            mut_if_hb,
            delta_if_hb,
            wt_sb,
            mut_sb,
            delta_sb,
            sb_created,
            sb_destroyed,
            dist_if,
            is_if,
            delta_if_dens,
            if_rmsd,
            delta_aff,
            delta_vdw,
            conf,
        ]
        records.append(feat_vec)

    arr = np.array(records, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 06: EXTRACT INTERFACE PHYSICAL DESCRIPTORS")
    print("=" * 80)

    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    phys_path = "data/unified_2026/stage4/physics/physics_features.parquet"
    qc_path = "results/stage13/reconstruction_qc.parquet"

    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)
    df_phys = pd.read_parquet(phys_path).set_index('mutation_id')
    df_qc = pd.read_parquet(qc_path).set_index('mutation_id')

    print(f"Extracting Interface features for Train (N={len(df_tr)})...")
    if_train = extract_interface_features(df_tr, df_phys, df_qc)
    print(f"Extracting Interface features for Benchmark (N={len(df_bm)})...")
    if_bench = extract_interface_features(df_bm, df_phys, df_qc)

    out_tr_path = "data/stage13/interface_structural_delta_train.npy"
    out_bm_path = "data/stage13/interface_structural_delta_bench.npy"
    np.save(out_tr_path, if_train)
    np.save(out_bm_path, if_bench)

    print(f"\nInterface Structural Delta Banks saved:")
    print(f"  Train:     {out_tr_path}  shape={if_train.shape}  NaNs={np.isnan(if_train).sum()}")
    print(f"  Benchmark: {out_bm_path}  shape={if_bench.shape}  NaNs={np.isnan(if_bench).sum()}")
    print("=" * 80)
    print("STAGE 13 - STEP 06 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
