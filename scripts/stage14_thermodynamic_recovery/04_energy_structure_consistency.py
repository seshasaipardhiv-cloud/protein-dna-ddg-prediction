"""
Stage 14 - Step 04: Energy x Structure Consistency Index
=========================================================
Per Stage 14 Section 14:
  Compares structural perturbation magnitude vs thermodynamic energy delta:
    - structural_delta_norm: ||Delta X_struct||
    - energy_delta_norm: |Delta E_total|
    - energy_uncertainty: sigma_E
  Constructs:
    C_phys = exp( - |norm(Delta E) - norm(Delta X)| / (1 + sigma_E) ) in [0, 1]
    Physically inconsistent mutations (high strain or geometric mismatch) receive lower confidence.
  
  Outputs:
    results/stage14/energy_structure_consistency.parquet
    results/stage14/energy_structure_consistency.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 04: ENERGY X STRUCTURE CONSISTENCY")
    print("=" * 80)

    thermo_path = "results/stage14/thermodynamic_perturbations.parquet"
    unc_path = "results/stage14/energy_uncertainty.parquet"
    assert os.path.exists(thermo_path) and os.path.exists(unc_path)

    df_th = pd.read_parquet(thermo_path).set_index('mutation_id')
    df_unc = pd.read_parquet(unc_path).set_index('mutation_id')

    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")
    prot_all = np.vstack([prot_bm, prot_tr])

    struct_norms = np.linalg.norm(prot_all, axis=1)
    struct_norms_scaled = struct_norms / (np.std(struct_norms) + 1e-4)

    records = []
    idx = 0
    for mid, row_th in df_th.iterrows():
        row_u = df_unc.loc[mid] if mid in df_unc.index else None
        if isinstance(row_u, pd.DataFrame): row_u = row_u.iloc[0]

        d_e = float(row_th['delta_E_total'])
        sig_e = float(row_u['sigma_E']) if row_u is not None else 0.5

        s_norm = struct_norms_scaled[idx]
        e_norm = abs(d_e) / 5.0  # normalize scale

        # Physical consistency index in [0, 1]
        diff = abs(e_norm - s_norm)
        c_phys = float(np.exp(-diff / (1.0 + sig_e)))
        coherent = bool(c_phys >= 0.40)

        records.append({
            'mutation_id': mid,
            'dataset_split': row_th['dataset_split'],
            'structural_delta_norm': round(float(struct_norms[idx]), 4),
            'energy_delta_total': round(d_e, 4),
            'energy_uncertainty_sigma': round(sig_e, 4),
            'C_phys': round(c_phys, 4),
            'is_physically_coherent': coherent,
        })
        idx += 1

    df_cons = pd.DataFrame(records)

    out_pq = "results/stage14/energy_structure_consistency.parquet"
    out_csv = "results/stage14/energy_structure_consistency.csv"
    df_cons.to_parquet(out_pq, index=False)
    df_cons.to_csv(out_csv, index=False)

    print(f"\nEnergy-Structure Consistency Summary:")
    print(f"  Total Evaluated: {len(df_cons)}")
    print(f"  Mean C_phys:     {df_cons['C_phys'].mean():.4f}")
    print(f"  Physically Coherent: {df_cons['is_physically_coherent'].sum()} / {len(df_cons)} ({df_cons['is_physically_coherent'].mean()*100:.1f}%)")
    print(f"  Saved to: {out_pq}")
    print("=" * 80)
    print("STAGE 14 - STEP 04 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
