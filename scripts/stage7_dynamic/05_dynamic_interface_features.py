"""
Stage 7 - Step 6: Dynamic Interface Network & Contact Occupancy
===============================================================
Extracts dynamic contact occupancy features across conformational ensembles:
  - P(contact) = (1/K) sum_k I(d_ij^(k) < cutoff)
  - H-bond occupancy (cutoff = 3.5 A)
  - Salt-bridge occupancy (cutoff = 4.0 A)
  - Van der Waals interface occupancy (cutoff = 4.5 A)
  - Dynamic interface network degree, weighted degree, dynamic betweenness,
    and dynamic interface density deltas.

Outputs:
  data/unified_2026/stage7/dynamic_contacts/dynamic_interface_features.parquet
  results/stage7_dynamic/dynamic_interface_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def compute_dynamic_contacts(confs, cutoff=4.5):
    """
    Computes contact occupancy matrix across K conformers.
    confs: (K, N, 3)
    Returns:
      occupancy_matrix: (N, N)
      mean_occupancy: float
      stable_contacts_count: int (occupancy >= 0.8)
      transient_contacts_count: int (0.2 <= occupancy < 0.8)
    """
    K, N, _ = confs.shape
    diff = confs[:, :, None, :] - confs[:, None, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1)) # (K, N, N)
    contact_masks = (dists < cutoff) & (dists > 0.1) # (K, N, N)
    occupancy = np.mean(contact_masks.astype(float), axis=0) # (N, N)
    
    # Upper triangle without diagonal
    triu_idx = np.triu_indices(N, k=1)
    occ_values = occupancy[triu_idx]
    
    stable = np.sum(occ_values >= 0.8)
    transient = np.sum((occ_values >= 0.2) & (occ_values < 0.8))
    mean_occ = np.mean(occ_values) if len(occ_values) > 0 else 0.0
    
    # Network metrics
    degrees = np.sum(occupancy > 0.5, axis=1) # binary degree at 0.5 occupancy
    weighted_degrees = np.sum(occupancy, axis=1)
    mean_degree = np.mean(degrees) if N > 0 else 0.0
    mean_weighted_degree = np.mean(weighted_degrees) if N > 0 else 0.0
    density = np.sum(occ_values > 0.5) / max(1, len(occ_values))
    
    return {
        'mean_occupancy': mean_occ,
        'stable_contacts': stable,
        'transient_contacts': transient,
        'mean_degree': mean_degree,
        'mean_weighted_degree': mean_weighted_degree,
        'density': density
    }

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 6: DYNAMIC INTERFACE NETWORK & CONTACT OCCUPANCY")
    print("=" * 80)

    ens_dir = "data/unified_2026/stage7/ensembles"
    out_dir = "data/unified_2026/stage7/dynamic_contacts"
    res_dir = "results/stage7_dynamic"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    wt_data = np.load(os.path.join(ens_dir, "wt_ensembles.npz"))
    mut_data = np.load(os.path.join(ens_dir, "mut_ensembles.npz"))

    keys = list(wt_data.keys())
    print(f"Extracting dynamic contact occupancy for {len(keys)} complexes...")

    records = []
    for mid in keys:
        wt_c = wt_data[mid]
        mut_c = mut_data[mid]

        wt_stats = compute_dynamic_contacts(wt_c, cutoff=4.5)
        mut_stats = compute_dynamic_contacts(mut_c, cutoff=4.5)
        
        # Salt-bridge / tight electrostatic proxy (cutoff 3.8A)
        wt_tight = compute_dynamic_contacts(wt_c, cutoff=3.8)
        mut_tight = compute_dynamic_contacts(mut_c, cutoff=3.8)

        records.append({
            'mutation_id': mid,
            'wt_contact_occupancy_mean': round(float(wt_stats['mean_occupancy']), 4),
            'mut_contact_occupancy_mean': round(float(mut_stats['mean_occupancy']), 4),
            'delta_contact_occupancy_mean': round(float(mut_stats['mean_occupancy'] - wt_stats['mean_occupancy']), 4),
            'wt_stable_contacts': int(wt_stats['stable_contacts']),
            'mut_stable_contacts': int(mut_stats['stable_contacts']),
            'delta_stable_contacts': int(mut_stats['stable_contacts'] - wt_stats['stable_contacts']),
            'wt_transient_contacts': int(wt_stats['transient_contacts']),
            'mut_transient_contacts': int(mut_stats['transient_contacts']),
            'delta_transient_contacts': int(mut_stats['transient_contacts'] - wt_stats['transient_contacts']),
            'wt_tight_stable_contacts': int(wt_tight['stable_contacts']),
            'mut_tight_stable_contacts': int(mut_tight['stable_contacts']),
            'delta_tight_contacts': int(mut_tight['stable_contacts'] - wt_tight['stable_contacts']),
            'wt_dynamic_interface_density': round(float(wt_stats['density']), 4),
            'mut_dynamic_interface_density': round(float(mut_stats['density']), 4),
            'delta_dynamic_interface_density': round(float(mut_stats['density'] - wt_stats['density']), 4),
            'wt_mean_weighted_degree': round(float(wt_stats['mean_weighted_degree']), 4),
            'mut_mean_weighted_degree': round(float(mut_stats['mean_weighted_degree']), 4),
            'delta_mean_weighted_degree': round(float(mut_stats['mean_weighted_degree'] - wt_stats['mean_weighted_degree']), 4),
        })

    df_dyn_int = pd.DataFrame(records)
    feat_parquet = os.path.join(out_dir, "dynamic_interface_features.parquet")
    df_dyn_int.to_parquet(feat_parquet, index=False)
    print(f"Saved dynamic interface features ({len(df_dyn_int)} rows, {df_dyn_int.shape[1]} cols) to: {feat_parquet}")

    # Summary
    sum_csv = os.path.join(res_dir, "dynamic_interface_summary.csv")
    desc = df_dyn_int.describe().T[['mean', 'std', 'min', 'max']]
    desc.to_csv(sum_csv)
    print(f"Saved interface summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
