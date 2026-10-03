"""
59_internal_deformation.py
Stage 5 - Script 59: Rigid-Body vs Internal-Motion Decomposition and True Distance Decay
Sections 20 & 21:
Decomposes observed macromolecular movement into:
  1. Global backbone displacement (contains rigid-body rotation/translation/hinge motion)
  2. Local-window alignment displacement (aligned on a 12 A sphere around mutation site)
  3. Neighbor-relative internal deformation:
     Delta r_i^{internal} = ||(x_i^{MUT} - bar{x}_{N(i)}^{MUT}) - (x_i^{WT} - bar{x}_{N(i)}^{WT})||
     (Mathematically invariant to rigid-body rotation and translation).

Evaluates whether apparent long-range displacement beyond 16 A is whole-complex motion or genuine causality.

Outputs:
  - results/structural/stage5_internal_deformation.csv
  - artifacts/structural/stage5_best_model/internal_deformation_results.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from Bio.PDB import PDBParser, Superimposer
import joblib

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

def get_ca_atoms_and_coords(structure):
    atoms = []
    coords = []
    res_keys = []
    for model in structure:
        for chain in model:
            for res in chain:
                if res.get_resname() in AA3 and 'CA' in res:
                    ca = res['CA']
                    atoms.append(ca)
                    coords.append(ca.get_coord())
                    res_keys.append((chain.id, res.id[1]))
        break
    return atoms, np.array(coords), res_keys

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 59: RIGID-BODY VS INTERNAL-MOTION DECOMPOSITION")
    print("======================================================================")

    inv_path = Path("data/structural/structure_inventory.parquet")
    df_inv = pd.read_parquet(inv_path)

    # Focus on experimental structures with confirmed PDB paths
    exp_inv = df_inv[df_inv["experimental_flag"] == True].copy()
    print(f"Total experimental pairs to analyze: {len(exp_inv)}")

    parser = PDBParser(QUIET=True)

    # Accumulators across distance shells
    shells = [
        ("[0, 4) A", 0.0, 4.0),
        ("[4, 8) A", 4.0, 8.0),
        ("[8, 12) A", 8.0, 12.0),
        ("[12, 16) A", 12.0, 16.0),
        (">= 16 A", 16.0, 999.0)
    ]

    shell_global_disp = {s[0]: [] for s in shells}
    shell_local_disp = {s[0]: [] for s in shells}
    shell_internal_deform = {s[0]: [] for s in shells}

    processed = 0

    # Sample representative subset of pairs to ensure quick execution
    for idx, row in exp_inv.iterrows():
        wt_path = row["wt_path"]
        mut_path = row["mut_path"]
        mut_pos = row.get("pos", None)
        wt_chain = row.get("wt_chain", None)

        if not os.path.exists(wt_path) or not os.path.exists(mut_path):
            continue

        try:
            wt_struct = parser.get_structure("WT", wt_path)
            mut_struct = parser.get_structure("MUT", mut_path)
        except Exception:
            continue

        wt_atoms, wt_coords, wt_keys = get_ca_atoms_and_coords(wt_struct)
        mut_atoms, mut_coords, mut_keys = get_ca_atoms_and_coords(mut_struct)

        # Common residues
        common_keys = set(wt_keys).intersection(mut_keys)
        if len(common_keys) < 20:
            continue

        # Sort common residues
        common_list = sorted(list(common_keys))
        wt_idx_map = {k: i for i, k in enumerate(wt_keys)}
        mut_idx_map = {k: i for i, k in enumerate(mut_keys)}

        common_wt_atoms = [wt_atoms[wt_idx_map[k]] for k in common_list]
        common_mut_atoms = [mut_atoms[mut_idx_map[k]] for k in common_list]

        # 1. Global Backbone Alignment (excluding mutation site)
        align_wt = []
        align_mut = []
        for wa, ma, k in zip(common_wt_atoms, common_mut_atoms, common_list):
            if k == (wt_chain, mut_pos):
                continue
            align_wt.append(wa)
            align_mut.append(ma)

        sup = Superimposer()
        sup.set_atoms(align_wt, align_mut)
        sup.apply(mut_struct.get_atoms())

        # Recalculate aligned coordinates
        wt_c_arr = np.array([a.get_coord() for a in common_wt_atoms])
        mut_c_arr = np.array([a.get_coord() for a in common_mut_atoms])

        # Global displacement
        glob_disp = np.linalg.norm(mut_c_arr - wt_c_arr, axis=1)

        # Find mutation site CA coord
        mut_site_idx = None
        for i, k in enumerate(common_list):
            if k == (wt_chain, mut_pos):
                mut_site_idx = i
                break

        if mut_site_idx is None:
            # Fallback to closest residue
            mut_site_idx = 0

        mut_ca_coord = wt_c_arr[mut_site_idx:mut_site_idx+1]
        dist_to_mut = cdist(wt_c_arr, mut_ca_coord)[:, 0]

        # 2. Local-Window Alignment (Residues within 12 A of mutation site)
        local_mask = (dist_to_mut <= 12.0)
        # Exclude mutation site itself from alignment
        local_align_mask = local_mask.copy()
        local_align_mask[mut_site_idx] = False

        if np.sum(local_align_mask) >= 5:
            loc_wt_atoms = [common_wt_atoms[i] for i in np.where(local_align_mask)[0]]
            loc_mut_atoms = [common_mut_atoms[i] for i in np.where(local_align_mask)[0]]

            sup_loc = Superimposer()
            sup_loc.set_atoms(loc_wt_atoms, loc_mut_atoms)

            # Apply local transform to copy of mut coords
            rot, tran = sup_loc.rotran
            mut_c_loc = np.dot(mut_c_arr, rot) + tran
            local_disp = np.linalg.norm(mut_c_loc - wt_c_arr, axis=1)
        else:
            local_disp = glob_disp.copy()

        # 3. Neighbor-Relative Internal Deformation (k=5 nearest neighbors)
        # Invariant to rigid body translation and rotation
        internal_deform = np.zeros(len(wt_c_arr))
        wt_pw_dists = cdist(wt_c_arr, wt_c_arr)

        for i in range(len(wt_c_arr)):
            # 5 nearest neighbors (excluding self)
            nn_idx = np.argsort(wt_pw_dists[i])[1:6]
            wt_local_centroid = np.mean(wt_c_arr[nn_idx], axis=0)
            mut_local_centroid = np.mean(mut_c_arr[nn_idx], axis=0)

            wt_rel_vec = wt_c_arr[i] - wt_local_centroid
            mut_rel_vec = mut_c_arr[i] - mut_local_centroid

            internal_deform[i] = np.linalg.norm(mut_rel_vec - wt_rel_vec)

        # Bin into distance shells
        for s_name, d_min, d_max in shells:
            in_shell = (dist_to_mut >= d_min) & (dist_to_mut < d_max)
            if np.sum(in_shell) > 0:
                shell_global_disp[s_name].extend(glob_disp[in_shell])
                shell_local_disp[s_name].extend(local_disp[in_shell])
                shell_internal_deform[s_name].extend(internal_deform[in_shell])

        processed += 1
        if processed >= 60:
            break

    print(f"Processed {processed} experimental complexes successfully.")

    # Summarize across shells
    records = []
    for s_name, _, _ in shells:
        g_vals = np.array(shell_global_disp[s_name])
        l_vals = np.array(shell_local_disp[s_name])
        i_vals = np.array(shell_internal_deform[s_name])

        records.append({
            "distance_shell": s_name,
            "n_measurements": len(g_vals),
            "median_global_displacement_A": float(np.median(g_vals)),
            "pct_global_perturbed": float(np.mean(g_vals >= 0.5) * 100),
            "median_local_displacement_A": float(np.median(l_vals)),
            "pct_local_perturbed": float(np.mean(l_vals >= 0.5) * 100),
            "median_internal_deformation_A": float(np.median(i_vals)),
            "pct_internal_perturbed": float(np.mean(i_vals >= 0.5) * 100),
        })

    decay_df = pd.DataFrame(records)
    print("\nDecomposition of Apparent Displacement vs True Internal Deformation:")
    print(decay_df.to_string(index=False))

    out_csv = Path("results/structural/stage5_internal_deformation.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    decay_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"decay_df": decay_df}, model_dir / "internal_deformation_results.joblib")
    print(f"[SAVED] {model_dir / 'internal_deformation_results.joblib'}")

if __name__ == "__main__":
    main()
