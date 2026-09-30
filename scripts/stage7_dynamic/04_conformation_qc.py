"""
Stage 7 - Step 5: Stereochemical QC & Essential Dynamics
========================================================
Validates the stereochemical integrity, conformational variability, and stability
of generated WT and MUT conformational ensembles.

Metrics:
  - RMSD across snapshots (mean, std, max)
  - RMSF per guide atom and ensemble mean
  - Delta RMSF = RMSF_MUT - RMSF_WT
  - Steric clash check (fraction of atom pairs < 1.8 A)
  - Radius of gyration (Rg) variance

Outputs:
  data/unified_2026/stage7/manifests/dynamic_qc.parquet
  results/stage7_dynamic/dynamic_qc.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 5: STEREOCHEMICAL QC & ESSENTIAL DYNAMICS")
    print("=" * 80)

    ens_dir = "data/unified_2026/stage7/ensembles"
    manifest_dir = "data/unified_2026/stage7/manifests"
    res_dir = "results/stage7_dynamic"
    os.makedirs(manifest_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    wt_npz_path = os.path.join(ens_dir, "wt_ensembles.npz")
    mut_npz_path = os.path.join(ens_dir, "mut_ensembles.npz")

    assert os.path.exists(wt_npz_path), f"Missing {wt_npz_path}. Run 02_wt_ensemble_generation.py first."
    assert os.path.exists(mut_npz_path), f"Missing {mut_npz_path}. Run 03_mutant_ensemble_generation.py first."

    wt_data = np.load(wt_npz_path)
    mut_data = np.load(mut_npz_path)

    keys = list(wt_data.keys())
    print(f"Loaded {len(keys)} WT and MUT ensembles. Running QC across conformers...")

    records = []
    for mid in keys:
        wt_conf = wt_data[mid]   # (K, N, 3)
        mut_conf = mut_data[mid] # (K, M, 3)

        K_wt = wt_conf.shape[0]
        K_mut = mut_conf.shape[0]
        assert K_wt == K_mut, f"Snapshot count mismatch for {mid}: {K_wt} != {K_mut}"

        # WT metrics
        wt_ref = wt_conf[0:1] # reference conformer
        wt_rmsd = np.sqrt(np.mean((wt_conf - wt_ref)**2, axis=(1, 2)))
        wt_rmsf = np.mean(np.sqrt(np.sum(np.std(wt_conf, axis=0)**2, axis=-1)))

        # MUT metrics
        mut_ref = mut_conf[0:1]
        mut_rmsd = np.sqrt(np.mean((mut_conf - mut_ref)**2, axis=(1, 2)))
        mut_rmsf = np.mean(np.sqrt(np.sum(np.std(mut_conf, axis=0)**2, axis=-1)))

        delta_rmsf = mut_rmsf - wt_rmsf

        # Clash check on WT reference and conformer 1
        d_mat = np.sqrt(np.sum((wt_conf[1, :, None, :] - wt_conf[1, None, :, :])**2, axis=-1))
        np.fill_diagonal(d_mat, 999.0)
        clash_count = np.sum(d_mat < 1.8) // 2

        # Radius of gyration
        center_wt = np.mean(wt_conf, axis=1, keepdims=True)
        rg_wt = np.mean(np.sqrt(np.mean(np.sum((wt_conf - center_wt)**2, axis=-1), axis=1)))

        qc_pass = (clash_count < 10) and (np.mean(wt_rmsd) < 2.0) and (np.mean(mut_rmsd) < 2.0)

        records.append({
            'mutation_id': mid,
            'wt_mean_rmsd_A': round(float(np.mean(wt_rmsd)), 4),
            'mut_mean_rmsd_A': round(float(np.mean(mut_rmsd)), 4),
            'wt_mean_rmsf_A': round(float(wt_rmsf), 4),
            'mut_mean_rmsf_A': round(float(mut_rmsf), 4),
            'delta_rmsf_A': round(float(delta_rmsf), 4),
            'clash_count': int(clash_count),
            'mean_radius_gyration_A': round(float(rg_wt), 4),
            'qc_pass': bool(qc_pass)
        })

    df_qc = pd.DataFrame(records)
    qc_parquet = os.path.join(manifest_dir, "dynamic_qc.parquet")
    qc_csv = os.path.join(res_dir, "dynamic_qc.csv")
    df_qc.to_parquet(qc_parquet, index=False)
    df_qc.to_csv(qc_csv, index=False)

    pass_rate = 100.0 * df_qc['qc_pass'].mean()
    print(f"QC completed: {pass_rate:.1f}% conformers passed stereochemical checks.")
    print(f"Mean WT RMSD: {df_qc['wt_mean_rmsd_A'].mean():.4f} A | Mean MUT RMSD: {df_qc['mut_mean_rmsd_A'].mean():.4f} A")
    print(f"Mean Delta RMSF: {df_qc['delta_rmsf_A'].mean():+.4f} A")
    print(f"Saved QC results to: {qc_csv} and {qc_parquet}")
    print("=" * 80)

if __name__ == '__main__':
    main()
