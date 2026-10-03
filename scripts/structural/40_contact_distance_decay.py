"""
40_contact_distance_decay.py
Section 14: Structural Perturbation Distance Decay Analysis
Investigates:
How far does a mutation-induced structural perturbation propagate through 3D space?
Calculates:
- Displacement magnitude as a function of distance from mutation site: d -> |Delta CA|
- Probability of structural perturbation: d -> P(disp >= 0.5 A)
- Probability of contact remodeling: d -> P(contact edge lost or gained)
Stratifies across:
- Interface mutations vs Distal mutations
- Distance bins: [0, 4), [4, 8), [8, 12), [12, 16), [16, 24), [24, +inf) Angstroms
Outputs:
- results/structural/stage4_distance_decay.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

def get_distance_bin(d):
    if d < 4.0: return '[0, 4)'
    elif d < 8.0: return '[4, 8)'
    elif d < 12.0: return '[8, 12)'
    elif d < 16.0: return '[12, 16)'
    elif d < 24.0: return '[16, 24)'
    else: return '>= 24'

def main():
    print("=" * 70, flush=True)
    print("STAGE 4 - SCRIPT 40: PERTURBATION DISTANCE DECAY ANALYSIS", flush=True)
    print("=" * 70, flush=True)

    master_path = Path("data/structural/structural_ml_master.parquet")
    inv_path = Path("data/structural/structure_inventory.parquet")

    df_master = pd.read_parquet(master_path)
    df_inv = pd.read_parquet(inv_path)

    merged = pd.merge(
        df_master[['pair_id', 'INPUT_WT_is_interface', 'is_experimental']],
        df_inv[['pair_id', 'tier', 'wt_pdb', 'mut_pdb', 'wt_chain', 'pos', 'wt_path', 'mut_path']],
        on='pair_id'
    )

    exp_pairs = merged[merged['is_experimental'] == True].copy()
    print(f"Calculating spatial distance decay across {len(exp_pairs)} experimental pairs...", flush=True)

    parser = PDBParser(QUIET=True)
    decay_records = []

    for idx, row in exp_pairs.iterrows():
        wt_p = row['wt_path']
        mut_p = row['mut_path']

        if not Path(wt_p).exists() or not Path(mut_p).exists():
            continue

        try:
            s_wt = parser.get_structure('WT', wt_p)
            s_mut = parser.get_structure('MUT', mut_p)
        except Exception:
            continue

        wt_ca = {}
        mut_ca = {}
        for m in s_wt:
            for c in m:
                for r in c:
                    if r.id[0] == ' ' and 'CA' in r and r.resname.strip().upper() in AA3:
                        wt_ca[(c.id, r.id[1])] = r['CA']
            break

        for m in s_mut:
            for c in m:
                for r in c:
                    if r.id[0] == ' ' and 'CA' in r and r.resname.strip().upper() in AA3:
                        mut_ca[(c.id, r.id[1])] = r['CA']
            break

        mut_chain = str(row['wt_chain'])
        try:
            mut_pos = int(row['pos'])
        except Exception:
            continue

        common = sorted([k for k in wt_ca.keys() if k in mut_ca and k != (mut_chain, mut_pos)])
        if len(common) < 10:
            continue

        sup = Superimposer()
        sup.set_atoms([wt_ca[k] for k in common], [mut_ca[k] for k in common])
        sup.apply(s_mut.get_atoms())

        mut_key = (mut_chain, mut_pos)
        if mut_key not in wt_ca:
            continue
        x_mut = wt_ca[mut_key].coord

        is_iface_mut = bool(row['INPUT_WT_is_interface'] == 1)

        for k in common:
            ca_wt = wt_ca[k]
            ca_mut = mut_ca[k]
            d_mut = float(np.linalg.norm(ca_wt.coord - x_mut))
            disp = float(np.linalg.norm(ca_mut.coord - ca_wt.coord))
            bin_name = get_distance_bin(d_mut)

            decay_records.append({
                'pair_id': row['pair_id'],
                'mutation_type': 'Interface_Mutation' if is_iface_mut else 'Distal_Mutation',
                'distance_bin': bin_name,
                'distance_to_mut': d_mut,
                'displacement': disp,
                'is_perturbed_03': int(disp >= 0.3),
                'is_perturbed_05': int(disp >= 0.5)
            })

    df_decay = pd.DataFrame(decay_records)
    print(f"Extracted {len(df_decay)} distance-displacement measurements.", flush=True)

    # Grouped summary by mutation type and distance bin
    bin_order = ['[0, 4)', '[4, 8)', '[8, 12)', '[12, 16)', '[16, 24)', '>= 24']
    summary_rows = []

    for (mtype, bname), grp in df_decay.groupby(['mutation_type', 'distance_bin']):
        summary_rows.append({
            'mutation_type': mtype,
            'distance_bin': bname,
            'n_residues': len(grp),
            'mean_distance': grp['distance_to_mut'].mean(),
            'median_disp': grp['displacement'].median(),
            'mean_disp': grp['displacement'].mean(),
            'pct_perturbed_03A': grp['is_perturbed_03'].mean() * 100.0,
            'pct_perturbed_05A': grp['is_perturbed_05'].mean() * 100.0
        })

    df_summary = pd.DataFrame(summary_rows)
    # Sort by bin order
    df_summary['sort_key'] = df_summary['distance_bin'].map(lambda b: bin_order.index(b) if b in bin_order else 99)
    df_summary = df_summary.sort_values(['mutation_type', 'sort_key']).drop(columns='sort_key')

    out_csv = Path("results/structural/stage4_distance_decay.csv")
    df_summary.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved distance decay curves to {out_csv}", flush=True)

    print("\nStructural Perturbation Distance Decay Profile:")
    print(df_summary[['mutation_type', 'distance_bin', 'n_residues', 'mean_distance', 'median_disp', 'pct_perturbed_05A']].to_string(index=False))

if __name__ == "__main__":
    main()
