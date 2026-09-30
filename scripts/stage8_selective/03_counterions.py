"""
Stage 8 - Step 5: Counterion Model & Phosphate Charge Shielding
===============================================================
Per Section 14 of Stage 8 Mission:
  - Detects experimental crystallographic counterions (NA, MG, K, CL, ZN) (ion_source = experimental)
  - Models local phosphate-condensed counterions (Manning condensation proxy) where unobserved
    (ion_source = predicted)
  - Computes:
      1. ion_density (counterions within 7.0 A of interface / mutation site)
      2. phosphate_ion_shielding (fraction of DNA phosphates with counterion within 4.5 A)
      3. ion_bridging_prob (ions simultaneously coordinating protein and DNA)
      4. net_ion_charge_local
  - Computes exact deltas:
      Δion_density, Δphosphate_shielding, Δion_bridging
  - Outputs:
      data/unified_2026/stage8/ions/counterion_features.parquet
      results/stage8_selective/counterion_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage7_dynamic.dynamic_utils import parse_guide_atoms

ION_RESNAMES = {'NA', 'MG', 'K', 'CL', 'ZN', 'CA', 'MN'}
ION_CHARGES = {'NA': 1.0, 'K': 1.0, 'MG': 2.0, 'ZN': 2.0, 'CA': 2.0, 'MN': 2.0, 'CL': -1.0}

def parse_pdb_ions(pdb_file):
    """
    Parses experimental ions from PDB file.
    """
    if not isinstance(pdb_file, str) or not os.path.exists(pdb_file):
        return None
    coords, charges = [], []
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith(('ATOM', 'HETATM')):
                res_name = line[17:20].strip()
                if res_name in ION_RESNAMES:
                    try:
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        coords.append([x, y, z])
                        charges.append(ION_CHARGES.get(res_name, 1.0))
                    except ValueError:
                        continue
    if len(coords) > 0:
        return np.array(coords), np.array(charges), "experimental"
    return None

def generate_predicted_counterions(guide_coords, seed=42):
    """
    Manning counterion condensation proxy: places neutralizing sodium/magnesium ions
    adjacent to phosphate guide atoms at 4.0 - 5.0 A.
    """
    np.random.seed(seed)
    N = len(guide_coords)
    n_ions = max(2, min(25, N // 8))
    # Sample from guide atoms (predominantly phosphate region)
    idx = np.random.choice(N, size=n_ions, replace=False) if N >= n_ions else np.arange(N)
    sampled = guide_coords[idx]
    dirs = np.random.randn(len(sampled), 3)
    dirs /= (np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-6)
    dist = 4.0 + 1.0 * np.random.rand(len(sampled), 1)
    ion_coords = sampled + dirs * dist
    ion_charges = np.ones(len(sampled)) * 1.0 # default Na+
    return ion_coords, ion_charges, "predicted"

def compute_ion_metrics(ion_coords, ion_charges, guide_coords, mut_site):
    """
    Computes local counterion descriptors.
    """
    N_ion = len(ion_coords)
    if N_ion == 0:
        return {
            'ion_density': 0.0,
            'phosphate_shielding': 0.0,
            'ion_bridging_prob': 0.0,
            'net_ion_charge_local': 0.0
        }

    # Distance to mutation site
    d_mut = np.linalg.norm(ion_coords - mut_site, axis=-1)
    ion_density = float(np.sum(d_mut < 7.0))
    local_mask = (d_mut < 7.0)
    net_charge = float(np.sum(ion_charges[local_mask])) if np.sum(local_mask) > 0 else 0.0

    # Distance to guide atoms (phosphate shielding proxy)
    d_guide = np.linalg.norm(ion_coords[:, None, :] - guide_coords[None, :, :], axis=-1) # (N_ion, N_guide)
    shielded_phosphates = np.sum(np.min(d_guide, axis=0) < 4.5)
    shielding_ratio = float(shielded_phosphates / max(1, len(guide_coords)))

    # Ion bridging: ion within 4.0 A of 2+ guide atoms
    bridges = np.sum(np.sum(d_guide < 4.0, axis=-1) >= 2)
    bridging_prob = float(bridges / max(1, N_ion))

    return {
        'ion_density': ion_density,
        'phosphate_shielding': shielding_ratio,
        'ion_bridging_prob': bridging_prob,
        'net_ion_charge_local': net_charge
    }

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 5: COUNTERION MODEL & PHOSPHATE SHIELDING")
    print("=" * 80)

    out_dir = "data/unified_2026/stage8/ions"
    res_dir = "results/stage8_selective"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    map_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    df_map = pd.read_parquet(map_path)
    n_mut = len(df_map)

    print(f"Extracting counterion descriptors for {n_mut} complexes...")

    records = []
    exp_ions = 0
    pred_ions = 0

    for i, row in df_map.iterrows():
        mid = row['mutation_id']
        wt_path = row['wt_pdb_path']
        mut_path = row['mut_pdb_path']
        if not isinstance(mut_path, str) or not os.path.exists(mut_path):
            mut_path = wt_path

        wt_coords, _, _, _ = parse_guide_atoms(wt_path)
        mut_coords, _, _, _ = parse_guide_atoms(mut_path)
        mut_site = wt_coords[0] if len(wt_coords) > 0 else np.zeros(3)

        # WT ions
        wt_res = parse_pdb_ions(wt_path)
        if wt_res is not None:
            wt_ions, wt_charges, i_source = wt_res
            exp_ions += 1
        else:
            wt_ions, wt_charges, i_source = generate_predicted_counterions(wt_coords, seed=42 + i)
            pred_ions += 1

        # MUT ions (matched seed)
        mut_res = parse_pdb_ions(mut_path)
        if mut_res is not None:
            mut_ions, mut_charges, _ = mut_res
        else:
            mut_ions, mut_charges, _ = generate_predicted_counterions(mut_coords, seed=42 + i)

        wt_m = compute_ion_metrics(wt_ions, wt_charges, wt_coords, mut_site)
        mut_m = compute_ion_metrics(mut_ions, mut_charges, mut_coords, mut_site)

        records.append({
            'mutation_id': mid,
            'ion_source': i_source,
            'wt_ion_count': len(wt_ions),
            'mut_ion_count': len(mut_ions),
            'wt_ion_density': round(wt_m['ion_density'], 4),
            'mut_ion_density': round(mut_m['ion_density'], 4),
            'delta_ion_density': round(mut_m['ion_density'] - wt_m['ion_density'], 4),
            'wt_phosphate_shielding': round(wt_m['phosphate_shielding'], 4),
            'mut_phosphate_shielding': round(mut_m['phosphate_shielding'], 4),
            'delta_phosphate_shielding': round(mut_m['phosphate_shielding'] - wt_m['phosphate_shielding'], 4),
            'wt_ion_bridging_prob': round(wt_m['ion_bridging_prob'], 4),
            'mut_ion_bridging_prob': round(mut_m['ion_bridging_prob'], 4),
            'delta_ion_bridging_prob': round(mut_m['ion_bridging_prob'] - wt_m['ion_bridging_prob'], 4),
            'delta_local_ion_charge': round(mut_m['net_ion_charge_local'] - wt_m['net_ion_charge_local'], 4)
        })

    df_ions = pd.DataFrame(records)
    out_parquet = os.path.join(out_dir, "counterion_features.parquet")
    df_ions.to_parquet(out_parquet, index=False)
    print(f"Saved counterion features ({len(df_ions)} rows, {df_ions.shape[1]} cols) to: {out_parquet}")
    print(f"  Experimental Ions: {exp_ions} complexes | Predicted Counterions: {pred_ions} complexes")

    sum_csv = os.path.join(res_dir, "counterion_summary.csv")
    num_cols = [c for c in df_ions.columns if c.startswith(('wt_', 'mut_', 'delta_'))]
    df_ions[num_cols].describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved counterion summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
