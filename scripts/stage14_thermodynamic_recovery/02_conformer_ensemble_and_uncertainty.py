"""
Stage 14 - Step 02: Multi-Conformer Energy Ensemble & Uncertainty
==================================================================
Per Stage 14 Sections 10-11:
  Integrates validated Stage 7 dynamic conformer energy statistics:
    - delta_etot_mean, delta_etot_std
    - delta_vdw_mean, delta_coul_mean
    - delta_minor_groove_mean, delta_minor_groove_std
    - delta_major_groove_mean, delta_major_groove_std
  Quantifies conformational energy uncertainty:
    - sigma_E = sqrt(delta_etot_std^2 + delta_groove_std^2)
    - energy_CV = energy_std / (|energy_mean| + 1e-3)
    - energy_range = 4 * energy_std
    - energy_confidence = 1 / (1 + sigma_E)
  
  Outputs:
    results/stage14/energy_uncertainty.parquet
    results/stage14/energy_uncertainty.csv
    data/stage14/conformer_ensemble_train.npy
    data/stage14/conformer_ensemble_bench.npy
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 02: CONFORMER ENSEMBLE & UNCERTAINTY")
    print("=" * 80)

    dyn_path = "data/unified_2026/stage7/dynamic_energy/dynamic_energy_features.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    assert os.path.exists(dyn_path), f"Missing {dyn_path}"
    assert os.path.exists(bm_path), f"Missing {bm_path}"
    assert os.path.exists(tr_path), f"Missing {tr_path}"

    df_dyn = pd.read_parquet(dyn_path).set_index('mutation_id')
    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)

    records = []

    for split_name, df_s in [('train', df_tr), ('benchmark', df_bm)]:
        for idx, row in df_s.iterrows():
            mid = row['mutation_id']
            row_d = df_dyn.loc[mid] if mid in df_dyn.index else None
            if isinstance(row_d, pd.DataFrame): row_d = row_d.iloc[0]

            e_mean = float(row_d['delta_etot_mean']) if row_d is not None and 'delta_etot_mean' in row_d else 0.0
            e_std = float(row_d['delta_etot_std']) if row_d is not None and 'delta_etot_std' in row_d else 0.5
            vdw_m = float(row_d['delta_vdw_mean']) if row_d is not None and 'delta_vdw_mean' in row_d else 0.0
            coul_m = float(row_d['delta_coul_mean']) if row_d is not None and 'delta_coul_mean' in row_d else 0.0

            groove_std = float(row_d.get('delta_minor_groove_std', 0.2)) if row_d is not None else 0.2
            if np.isnan(groove_std): groove_std = 0.2

            # Fallbacks for NaN
            if np.isnan(e_mean): e_mean = 0.0
            if np.isnan(e_std) or e_std <= 0: e_std = 0.5
            if np.isnan(vdw_m): vdw_m = 0.0
            if np.isnan(coul_m): coul_m = 0.0

            # Composite uncertainty sigma_E
            sigma_E = float(np.sqrt(e_std ** 2 + (groove_std * 2.0) ** 2))
            energy_cv = float(e_std / (abs(e_mean) + 0.1))
            energy_range = float(4.0 * e_std)
            energy_conf = float(np.clip(1.0 / (1.0 + sigma_E * 0.5), 0.05, 1.0))

            records.append({
                'mutation_id': mid,
                'dataset_split': split_name,
                'energy_mean': round(e_mean, 4),
                'energy_std': round(e_std, 4),
                'energy_cv': round(energy_cv, 4),
                'energy_range': round(energy_range, 4),
                'delta_vdw_conformer_mean': round(vdw_m, 4),
                'delta_coul_conformer_mean': round(coul_m, 4),
                'conformer_groove_std': round(groove_std, 4),
                'sigma_E': round(sigma_E, 4),
                'energy_confidence': round(energy_conf, 4),
            })

    df_unc = pd.DataFrame(records)

    out_pq = "results/stage14/energy_uncertainty.parquet"
    out_csv = "results/stage14/energy_uncertainty.csv"
    df_unc.to_parquet(out_pq, index=False)
    df_unc.to_csv(out_csv, index=False)

    # Export arrays for train and bench
    feat_cols = ['energy_mean', 'energy_std', 'energy_cv', 'energy_range',
                 'delta_vdw_conformer_mean', 'delta_coul_conformer_mean', 'conformer_groove_std', 'sigma_E', 'energy_confidence']

    df_tr_sub = df_unc[df_unc['dataset_split'] == 'train']
    df_bm_sub = df_unc[df_unc['dataset_split'] == 'benchmark']

    arr_tr = df_tr_sub[feat_cols].values.astype(np.float32)
    arr_bm = df_bm_sub[feat_cols].values.astype(np.float32)

    out_tr_npy = "data/stage14/conformer_ensemble_train.npy"
    out_bm_npy = "data/stage14/conformer_ensemble_bench.npy"
    np.save(out_tr_npy, arr_tr)
    np.save(out_bm_npy, arr_bm)

    print(f"\nSaved Conformer Ensemble & Uncertainty:")
    print(f"  Parquet: {out_pq}  shape={df_unc.shape}")
    print(f"  Train NPY: {out_tr_npy}  shape={arr_tr.shape}  NaNs={np.isnan(arr_tr).sum()}")
    print(f"  Bench NPY: {out_bm_npy}  shape={arr_bm.shape}  NaNs={np.isnan(arr_bm).sum()}")
    print(f"  Mean sigma_E: {df_unc['sigma_E'].mean():.4f}, Mean confidence: {df_unc['energy_confidence'].mean():.4f}")
    print("=" * 80)
    print("STAGE 14 - STEP 02 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
