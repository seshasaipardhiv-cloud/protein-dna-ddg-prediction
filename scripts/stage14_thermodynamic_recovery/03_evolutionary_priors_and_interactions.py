"""
Stage 14 - Step 03: Evolutionary Priors & Energy x Evolution Interactions
========================================================================
Per Stage 14 Sections 12-13:
  - Reuses aligned ESM representation (133 features: embeddings, cosine similarity, distance)
  - Computes mutation likelihood proxy:
      Delta log P = -esm_euclidean_dist
      evol_score = 1.0 - esm_cosine_similarity
  - Constructs physically interpretable cross-modal interactions:
      * Delta E_electrostatic x evolutionary_score
      * Delta E_vdw x evolutionary_score
      * Delta E_interface x evolutionary_score
      * Delta E_Hbond x evolutionary_score
  
  Outputs:
    data/stage14/evolutionary_priors_train.npy
    data/stage14/evolutionary_priors_bench.npy
    results/stage14/evolutionary_priors_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def extract_evol_features(df_split, df_thermo):
    records = []

    esm_cols = [f'esm_feat_{i}' for i in range(128)]
    extra_esm = ['esm_cosine_similarity', 'esm_delta_norm', 'esm_euclidean_dist', 'esm_wt_norm', 'esm_mut_norm']

    for idx, row in df_split.iterrows():
        mid = row['mutation_id']
        row_th = df_thermo.loc[mid] if mid in df_thermo.index else None
        if isinstance(row_th, pd.DataFrame): row_th = row_th.iloc[0]

        # Extract ESM base features
        esm_vals = [float(row.get(c, 0.0)) for c in esm_cols]
        cos_sim = float(row.get('esm_cosine_similarity', 0.95))
        euc_dist = float(row.get('esm_euclidean_dist', 1.0))
        delta_norm = float(row.get('esm_delta_norm', 1.0))

        # Evolutionary likelihood proxy
        evol_score = float(np.clip(1.0 - cos_sim, 0.0, 2.0))
        delta_log_p = float(-euc_dist)

        # Energy terms from Step 01
        d_elec = float(row_th['delta_elec_total']) if row_th is not None else 0.0
        d_vdw = float(row_th['delta_vdw_total']) if row_th is not None else 0.0
        d_if = float(row_th['delta_interface_budget']) if row_th is not None else 0.0
        d_hb = float(row_th['delta_hbond_energy']) if row_th is not None else 0.0

        # Physical interaction terms
        int_elec_evol = float(d_elec * evol_score)
        int_vdw_evol = float(d_vdw * evol_score)
        int_if_evol = float(d_if * evol_score)
        int_hb_evol = float(d_hb * evol_score)

        feat_vec = [
            evol_score,
            delta_log_p,
            cos_sim,
            euc_dist,
            delta_norm,
            int_elec_evol,
            int_vdw_evol,
            int_if_evol,
            int_hb_evol,
        ] + esm_vals
        records.append(feat_vec)

    arr = np.array(records, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 03: EVOLUTIONARY PRIORS & INTERACTIONS")
    print("=" * 80)

    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    thermo_path = "results/stage14/thermodynamic_perturbations.parquet"

    assert os.path.exists(bm_path) and os.path.exists(tr_path) and os.path.exists(thermo_path)

    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)
    df_thermo = pd.read_parquet(thermo_path).set_index('mutation_id')

    print(f"Extracting Evolutionary Priors for Train (N={len(df_tr)})...")
    evol_tr = extract_evol_features(df_tr, df_thermo)
    print(f"Extracting Evolutionary Priors for Benchmark (N={len(df_bm)})...")
    evol_bm = extract_evol_features(df_bm, df_thermo)

    out_tr_npy = "data/stage14/evolutionary_priors_train.npy"
    out_bm_npy = "data/stage14/evolutionary_priors_bench.npy"
    np.save(out_tr_npy, evol_tr)
    np.save(out_bm_npy, evol_bm)

    summary = {
        "n_features": int(evol_tr.shape[1]),
        "train_shape": list(evol_tr.shape),
        "bench_shape": list(evol_bm.shape),
        "train_nans": int(np.isnan(evol_tr).sum()),
        "bench_nans": int(np.isnan(evol_bm).sum()),
    }
    out_sum = "results/stage14/evolutionary_priors_summary.json"
    with open(out_sum, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Evolutionary Priors:")
    print(f"  Train: {out_tr_npy}  shape={evol_tr.shape}  NaNs={summary['train_nans']}")
    print(f"  Bench: {out_bm_npy}  shape={evol_bm.shape}  NaNs={summary['bench_nans']}")
    print(f"  Summary: {out_sum}")
    print("=" * 80)
    print("STAGE 14 - STEP 03 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
