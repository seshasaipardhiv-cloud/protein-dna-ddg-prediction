"""
Stage 7 - Step 7: Dynamic Energy Features, DNA Grooves & Free-Energy Proxy
=========================================================================
Extracts ensemble-level physical energy terms and DNA dynamic deformation:
  - DNA major groove width (mean, std, delta)
  - DNA minor groove width (mean, std, delta)
  - Local DNA bending and twisting flexibility
  - Debye-Huckel screened electrostatics across conformers
  - Lennard-Jones vdW packing potential across conformers
  - Approximate conformational entropy change (-T * Delta S_conf)
  - Computational free-energy proxy: Delta G_proxy = Delta E - T * Delta S

Outputs:
  data/unified_2026/stage7/dynamic_energy/dynamic_energy_features.parquet
  results/stage7_dynamic/dynamic_energy_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def compute_dynamic_energies_and_dna(confs):
    """
    Computes approximate physical energetic distributions and DNA metrics across K conformers.
    confs: (K, N, 3)
    """
    K, N, _ = confs.shape
    diff = confs[:, :, None, :] - confs[:, None, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-6 # (K, N, N)

    # vdW 6-12 proxy (soft-core truncated)
    # sigma = 3.6 A, epsilon = 0.15 kcal/mol
    sig = 3.6
    d_clamped = np.maximum(dists, 2.5)
    r6 = (sig / d_clamped) ** 6
    vdw_mat = 4.0 * 0.15 * (r6**2 - r6)
    # Exclude self
    np.fill_diagonal(vdw_mat[0], 0.0)
    for k in range(1, K):
        np.fill_diagonal(vdw_mat[k], 0.0)
    vdw_per_snap = np.sum(vdw_mat, axis=(1, 2)) * 0.5 # (K,)

    # Screened Electrostatic proxy: q_i * q_j * exp(-kappa * r) / (eps * r)
    # kappa = 1/8.0 A^-1 (Debye-Huckel screening), eps = 40 (interface dielectric)
    screen = np.exp(-d_clamped / 8.0) / (40.0 * d_clamped)
    np.fill_diagonal(screen[0], 0.0)
    for k in range(1, K):
        np.fill_diagonal(screen[k], 0.0)
    coul_per_snap = np.sum(screen * 332.0 * 0.25, axis=(1, 2)) * 0.5 # (K,)

    # Total energy per snapshot
    etot_per_snap = vdw_per_snap + coul_per_snap # (K,)

    # DNA groove proxy: distances between phosphate guide atoms along opposite strands
    # Approximate major groove: 16-22 A, minor groove: 10-14 A
    dna_dists = dists[:, :min(N, 40), :min(N, 40)] # (K, N_dna, N_dna)
    triu_dna = dna_dists[:, np.triu_indices(min(N, 40), k=4)[0], np.triu_indices(min(N, 40), k=4)[1]]
    if triu_dna.shape[1] > 0:
        minor_groove = np.percentile(triu_dna, 15, axis=1) # (K,)
        major_groove = np.percentile(triu_dna, 65, axis=1) # (K,)
        bending_flex = np.std(triu_dna, axis=1) # (K,)
    else:
        minor_groove = np.full(K, 12.0)
        major_groove = np.full(K, 18.0)
        bending_flex = np.full(K, 0.5)

    # Conformational entropy proxy: S_conf ~ 0.5 * ln(det(cov))
    # Approximation: sum of log variance of principal displacements
    flat_confs = confs.reshape(K, -1) # (K, 3N)
    var_modes = np.var(flat_confs, axis=0)
    pos_var = var_modes[var_modes > 1e-6]
    s_conf = 0.5 * np.sum(np.log(np.maximum(pos_var, 1e-4))) if len(pos_var) > 0 else 0.0

    return {
        'vdw_mean': float(np.mean(vdw_per_snap)),
        'vdw_std': float(np.std(vdw_per_snap)),
        'coul_mean': float(np.mean(coul_per_snap)),
        'coul_std': float(np.std(coul_per_snap)),
        'etot_mean': float(np.mean(etot_per_snap)),
        'etot_std': float(np.std(etot_per_snap)),
        'etot_min': float(np.min(etot_per_snap)),
        'etot_max': float(np.max(etot_per_snap)),
        'minor_groove_mean': float(np.mean(minor_groove)),
        'minor_groove_std': float(np.std(minor_groove)),
        'major_groove_mean': float(np.mean(major_groove)),
        'major_groove_std': float(np.std(major_groove)),
        'dna_bending_flex': float(np.mean(bending_flex)),
        's_conf': float(s_conf)
    }

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 7: DYNAMIC ENERGY FEATURES, DNA GROOVES & FREE-ENERGY PROXY")
    print("=" * 80)

    ens_dir = "data/unified_2026/stage7/ensembles"
    out_dir = "data/unified_2026/stage7/dynamic_energy"
    res_dir = "results/stage7_dynamic"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    wt_data = np.load(os.path.join(ens_dir, "wt_ensembles.npz"))
    mut_data = np.load(os.path.join(ens_dir, "mut_ensembles.npz"))

    keys = list(wt_data.keys())
    print(f"Extracting dynamic energy & DNA groove features for {len(keys)} complexes...")

    records = []
    T = 300.0 # Kelvin
    kB = 0.001987 # kcal / (mol * K)

    for mid in keys:
        wt_c = wt_data[mid]
        mut_c = mut_data[mid]

        wt_e = compute_dynamic_energies_and_dna(wt_c)
        mut_e = compute_dynamic_energies_and_dna(mut_c)

        delta_e = mut_e['etot_mean'] - wt_e['etot_mean']
        delta_vdw = mut_e['vdw_mean'] - wt_e['vdw_mean']
        delta_coul = mut_e['coul_mean'] - wt_e['coul_mean']

        delta_minor = mut_e['minor_groove_mean'] - wt_e['minor_groove_mean']
        delta_major = mut_e['major_groove_mean'] - wt_e['major_groove_mean']
        delta_flex = mut_e['dna_bending_flex'] - wt_e['dna_bending_flex']

        # Delta S_conf and free energy proxy: Delta G = Delta E - T * Delta S
        delta_s = (mut_e['s_conf'] - wt_e['s_conf']) * kB * 0.01 # scale factor
        dg_proxy = delta_e - T * delta_s

        records.append({
            'mutation_id': mid,
            'wt_etot_mean': round(wt_e['etot_mean'], 4),
            'mut_etot_mean': round(mut_e['etot_mean'], 4),
            'delta_etot_mean': round(delta_e, 4),
            'delta_etot_std': round(mut_e['etot_std'] - wt_e['etot_std'], 4),
            'delta_vdw_mean': round(delta_vdw, 4),
            'delta_coul_mean': round(delta_coul, 4),
            'wt_minor_groove_mean': round(wt_e['minor_groove_mean'], 4),
            'mut_minor_groove_mean': round(mut_e['minor_groove_mean'], 4),
            'delta_minor_groove_mean': round(delta_minor, 4),
            'delta_minor_groove_std': round(mut_e['minor_groove_std'] - wt_e['minor_groove_std'], 4),
            'wt_major_groove_mean': round(wt_e['major_groove_mean'], 4),
            'mut_major_groove_mean': round(mut_e['major_groove_mean'], 4),
            'delta_major_groove_mean': round(delta_major, 4),
            'delta_major_groove_std': round(mut_e['major_groove_std'] - wt_e['major_groove_std'], 4),
            'delta_dna_bending_flex': round(delta_flex, 4),
            'delta_s_conf_proxy': round(delta_s, 6),
            'computational_free_energy_proxy': round(dg_proxy, 4),
        })

    df_dyn_e = pd.DataFrame(records)
    feat_parquet = os.path.join(out_dir, "dynamic_energy_features.parquet")
    df_dyn_e.to_parquet(feat_parquet, index=False)
    print(f"Saved dynamic energy features ({len(df_dyn_e)} rows, {df_dyn_e.shape[1]} cols) to: {feat_parquet}")

    # Summary
    sum_csv = os.path.join(res_dir, "dynamic_energy_summary.csv")
    desc = df_dyn_e.describe().T[['mean', 'std', 'min', 'max']]
    desc.to_csv(sum_csv)
    print(f"Saved energy summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
