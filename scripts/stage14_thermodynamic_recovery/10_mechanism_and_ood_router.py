"""
Stage 14 - Step 10: Mechanism Routing & Out-of-Distribution Safety Gate
=======================================================================
Per Stage 14 Sections 26-27:
  - Classifies mutation biophysical mechanism:
      * charge mechanism
      * H-bond rewiring mechanism
      * steric packing mechanism
      * interface disruption mechanism
      * DNA stacking mechanism
      * mixed mechanism
  - Estimates out-of-distribution (OOD) novelty distance to training manifold
  - Produces soft routing weights and OOD decay factor:
      energy_weight -> 0 when OOD distance is high
  
  Outputs:
    results/stage14/mechanism_and_ood_scores.parquet
    results/stage14/mechanism_router_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 10: MECHANISM ROUTING & OOD SAFETY GATE")
    print("=" * 80)

    thermo_path = "results/stage14/thermodynamic_perturbations.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    df_th = pd.read_parquet(thermo_path).set_index('mutation_id')
    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)

    # 1. Feature spaces for OOD detection
    th_tr = np.load("data/stage14/thermodynamic_perturbations_train.npy")
    th_bm = np.load("data/stage14/thermodynamic_perturbations_bench.npy")

    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")

    X_tr = np.hstack([prot_tr, th_tr])
    X_bm = np.hstack([prot_bm, th_bm])

    scaler = StandardScaler()
    X_tr_norm = scaler.fit_transform(X_tr)
    X_bm_norm = scaler.transform(X_bm)

    # Fit KNN on training manifold
    knn = NearestNeighbors(n_neighbors=5, metric='euclidean')
    knn.fit(X_tr_norm)

    tr_dists, _ = knn.kneighbors(X_tr_norm)
    bm_dists, _ = knn.kneighbors(X_bm_norm)

    mean_tr_dists = tr_dists.mean(axis=1)
    mean_bm_dists = bm_dists.mean(axis=1)

    threshold_ood = float(np.percentile(mean_tr_dists, 95))

    # 2. Compute mechanism & OOD scores
    records = []

    for split, df_s, dists_arr in [('train', df_tr, mean_tr_dists), ('benchmark', df_bm, mean_bm_dists)]:
        for idx, row in df_s.iterrows():
            mid = row['mutation_id']
            row_th = df_th.loc[mid] if mid in df_th.index else None

            d_coul = abs(float(row_th['delta_coulomb'])) if row_th is not None else 0.0
            d_hb = abs(float(row_th['delta_hbond_energy'])) if row_th is not None else 0.0
            d_vdw = abs(float(row_th['delta_vdw_total'])) if row_th is not None else 0.0
            d_stack = abs(float(row_th['delta_stack_energy'])) if row_th is not None else 0.0
            d_if = abs(float(row_th['delta_interface_budget'])) if row_th is not None else 0.0

            is_charge = bool(d_coul > 1.0)
            is_hb = bool(d_hb > 1.5)
            is_packing = bool(d_vdw > 1.0)
            is_stacking = bool(d_stack > 0.5)
            is_interface = bool(d_if > 1.0)

            mechanisms = []
            if is_charge: mechanisms.append('charge')
            if is_hb: mechanisms.append('hbond')
            if is_packing: mechanisms.append('packing')
            if is_stacking: mechanisms.append('stacking')
            if is_interface: mechanisms.append('interface')
            primary_mech = mechanisms[0] if len(mechanisms) == 1 else ('mixed' if len(mechanisms) > 1 else 'neutral')

            # OOD distance and penalty
            d_novelty = float(dists_arr[idx])
            ood_weight = float(np.exp(-max(0.0, d_novelty - threshold_ood) / 2.0))
            is_ood = bool(d_novelty > threshold_ood)

            records.append({
                'mutation_id': mid,
                'dataset_split': split,
                'primary_mechanism': primary_mech,
                'is_charge_mechanism': is_charge,
                'is_hbond_mechanism': is_hb,
                'is_packing_mechanism': is_packing,
                'is_interface_mechanism': is_interface,
                'is_stacking_mechanism': is_stacking,
                'ood_distance': round(d_novelty, 4),
                'ood_safety_weight': round(ood_weight, 4),
                'is_ood': is_ood,
            })

    df_out = pd.DataFrame(records)

    out_pq = "results/stage14/mechanism_and_ood_scores.parquet"
    out_csv = "results/stage14/mechanism_and_ood_scores.csv"
    df_out.to_parquet(out_pq, index=False)
    df_out.to_csv(out_csv, index=False)

    summary = {
        "ood_threshold_95pct": round(threshold_ood, 4),
        "benchmark_ood_count": int(df_out[df_out['dataset_split'] == 'benchmark']['is_ood'].sum()),
        "benchmark_mean_ood_safety_weight": round(float(df_out[df_out['dataset_split'] == 'benchmark']['ood_safety_weight'].mean()), 4),
        "mechanism_breakdown": df_out['primary_mechanism'].value_counts().to_dict(),
    }
    out_sum = "results/stage14/mechanism_router_summary.json"
    with open(out_sum, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nMechanism & OOD Summary:")
    print(f"  OOD Threshold (95% train): {threshold_ood:.4f}")
    print(f"  Benchmark OOD Cases:       {summary['benchmark_ood_count']} / 976")
    print(f"  Saved to: {out_pq}")
    print("=" * 80)
    print("STAGE 14 - STEP 10 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
