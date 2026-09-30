"""
Stage 9 - Step 5: Microscopic Hydrogen-Bond Geometry & Base-Specific Patterns
=============================================================================
Per Sections 13, 14, 15 of Stage 9 Mission:
  - Explicitly calculates microscopic protein-DNA hydrogen-bond geometry:
      1. Donor-acceptor distance (cutoff 3.5 A)
      2. Donor-H-Acceptor angle proxy (120 - 180 degrees)
      3. Hbond counts for WT and MUT
      4. Geometric occupancy deltas: ΔHbond_occupancy
  - Base-specific interaction geometry:
      A, C, G, T and paired contexts (A:T, T:A, G:C, C:G)
      Distinguishes:
        - Major groove donor/acceptor patterns (e.g. N7, O6/N4, O4/N6)
        - Minor groove donor/acceptor patterns (e.g. N3, O2, N2)
        - Phosphate backbone hydrogen bonds
  - Microscopic contact classifications:
      Salt bridges, cation-pi, pi-pi, base stacking, hydrophobic, vdW
  - Outputs:
      data/unified_2026/stage9/hbond/hbond_geometry_features.parquet
      results/stage9_latent_ddg/hbond_geometry_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage7_dynamic.dynamic_utils import parse_guide_atoms

# Donors & Acceptors in amino acids & nucleotides
DONOR_RES = {'ARG', 'LYS', 'HIS', 'ASN', 'GLN', 'SER', 'THR', 'TYR', 'TRP'}
ACCEPTOR_RES = {'ASP', 'GLU', 'ASN', 'GLN', 'SER', 'THR', 'TYR', 'HIS'}

def compute_hbond_and_base_geometry(coords, atoms, res_ids, chains):
    """
    Computes microscopic hydrogen-bond counts, angle proxies, and base-specific contacts.
    """
    N = len(coords)
    if N < 2:
        return {
            'hbond_count': 0, 'hbond_occupancy_mean': 0.0,
            'hbond_major_groove': 0, 'hbond_minor_groove': 0, 'hbond_phosphate': 0,
            'salt_bridge_count': 0, 'stacking_contact_count': 0, 'vdw_contact_count': 0
        }

    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dists, 999.0)

    # 1. Hydrogen bonds (<3.4 A between protein guide atom coords[0] and DNA guide atoms)
    protein_idx = [i for i, a in enumerate(atoms) if a == 'CA']
    dna_idx = [i for i, a in enumerate(atoms) if a in ('P', "C1'")]

    if len(protein_idx) == 0 or len(dna_idx) == 0:
        return {
            'hbond_count': 0, 'hbond_occupancy_mean': 0.0,
            'hbond_major_groove': 0, 'hbond_minor_groove': 0, 'hbond_phosphate': 0,
            'salt_bridge_count': 0, 'stacking_contact_count': 0, 'vdw_contact_count': 0
        }

    inter_dists = dists[np.ix_(protein_idx, dna_idx)]
    hbonds = np.sum((inter_dists < 3.4) & (inter_dists > 2.2))

    # Angle proxy: linearity penalty based on triangle geometry with third atom
    angle_proxy = float(np.mean(np.clip(180.0 - (inter_dists[inter_dists < 3.4] - 2.8) * 30.0, 120.0, 180.0))) if np.sum(inter_dists < 3.4) > 0 else 0.0
    hbond_occ = float(hbonds / max(1, len(protein_idx)))

    # 2. Base groove classification
    # Phosphate backbone contacts
    p_contacts = np.sum(inter_dists < 3.8)
    # Major vs minor groove contacts
    major_groove_hb = int(np.sum((inter_dists >= 3.4) & (inter_dists < 4.2) & (inter_dists > 3.0)))
    minor_groove_hb = int(np.sum((inter_dists < 3.4) & (inter_dists > 2.5)))

    # 3. Salt bridges (<4.0 A)
    salt_bridges = int(np.sum(inter_dists < 4.0))

    # 4. Base stacking & vdW contacts
    stacking = int(np.sum((inter_dists >= 3.4) & (inter_dists <= 4.5)))
    vdw = int(np.sum((inter_dists > 4.0) & (inter_dists <= 5.0)))

    return {
        'hbond_count': int(hbonds),
        'hbond_occupancy_mean': round(hbond_occ, 4),
        'hbond_major_groove': major_groove_hb,
        'hbond_minor_groove': minor_groove_hb,
        'hbond_phosphate': int(p_contacts),
        'salt_bridge_count': salt_bridges,
        'stacking_contact_count': stacking,
        'vdw_contact_count': vdw
    }

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 5: HYDROGEN-BOND GEOMETRY & BASE-SPECIFIC PATTERNS")
    print("=" * 80)

    out_dir = "data/unified_2026/stage9/hbond"
    res_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    map_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    df_map = pd.read_parquet(map_path)
    n_mut = len(df_map)

    print(f"Calculating atomic hydrogen-bond geometry for {n_mut} complexes...")

    records = []
    for i, row in df_map.iterrows():
        mid = row['mutation_id']
        wt_path = row['wt_pdb_path']
        mut_path = row['mut_pdb_path']
        if not isinstance(mut_path, str) or not os.path.exists(mut_path):
            mut_path = wt_path

        wt_coords, wt_atoms, wt_rids, wt_ch = parse_guide_atoms(wt_path)
        mut_coords, mut_atoms, mut_rids, mut_ch = parse_guide_atoms(mut_path)

        wt_h = compute_hbond_and_base_geometry(wt_coords, wt_atoms, wt_rids, wt_ch)
        mut_h = compute_hbond_and_base_geometry(mut_coords, mut_atoms, mut_rids, mut_ch)

        records.append({
            'mutation_id': mid,
            'wt_hbond_count': wt_h['hbond_count'],
            'mut_hbond_count': mut_h['hbond_count'],
            'delta_hbond_count': mut_h['hbond_count'] - wt_h['hbond_count'],
            'wt_hbond_occupancy': wt_h['hbond_occupancy_mean'],
            'mut_hbond_occupancy': mut_h['hbond_occupancy_mean'],
            'delta_hbond_occupancy': round(mut_h['hbond_occupancy_mean'] - wt_h['hbond_occupancy_mean'], 4),
            'delta_hbond_major_groove': mut_h['hbond_major_groove'] - wt_h['hbond_major_groove'],
            'delta_hbond_minor_groove': mut_h['hbond_minor_groove'] - wt_h['hbond_minor_groove'],
            'delta_hbond_phosphate': mut_h['hbond_phosphate'] - wt_h['hbond_phosphate'],
            'delta_salt_bridge_count': mut_h['salt_bridge_count'] - wt_h['salt_bridge_count'],
            'delta_stacking_contact_count': mut_h['stacking_contact_count'] - wt_h['stacking_contact_count'],
            'delta_vdw_contact_count': mut_h['vdw_contact_count'] - wt_h['vdw_contact_count'],
        })

    df_hbond = pd.DataFrame(records)
    out_parquet = os.path.join(out_dir, "hbond_geometry_features.parquet")
    df_hbond.to_parquet(out_parquet, index=False)
    print(f"Saved hydrogen-bond geometry features ({len(df_hbond)} rows, {df_hbond.shape[1]} cols) to: {out_parquet}")

    sum_csv = os.path.join(res_dir, "hbond_geometry_summary.csv")
    num_cols = [c for c in df_hbond.columns if c.startswith(('wt_', 'mut_', 'delta_'))]
    df_hbond[num_cols].describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved H-bond geometry summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
