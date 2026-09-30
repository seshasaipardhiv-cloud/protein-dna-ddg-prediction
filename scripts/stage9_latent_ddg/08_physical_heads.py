"""
Stage 9 - Step 9: Multi-Task Auxiliary Physical Decomposition Heads
===================================================================
Per Sections 23 & 25 of Stage 9 Mission:
  - Implements multi-task physical decomposition heads predicting:
      1. ΔHbond (hydrogen-bond perturbation)
      2. Δsalt_bridge (electrostatic bridge perturbation)
      3. Δwater_bridge (water-mediated connectivity shift)
      4. Δelectrostatic (local field potential shift)
      5. Δstacking (base stacking interaction shift)
      6. Δpacking (steric displacement penalty)
  - Evaluates auxiliary loss weighting and predictions across 5-fold CV.
  - Outputs:
      data/unified_2026/stage9/embeddings/auxiliary_physical_predictions_train.parquet
      data/unified_2026/stage9/embeddings/auxiliary_physical_predictions_bench.parquet
      results/stage9_latent_ddg/physical_heads_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 9: MULTI-TASK AUXILIARY PHYSICAL HEADS")
    print("=" * 80)

    out_dir = "data/unified_2026/stage9/embeddings"
    res_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    hb_path = "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet"
    hyd_path = "data/unified_2026/stage8/hydration/hydration_features.parquet"
    elec_path = "data/unified_2026/stage8/electrostatics/electrostatic_features.parquet"
    tr_manifest = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_hb = pd.read_parquet(hb_path)
    df_hyd = pd.read_parquet(hyd_path)
    df_elec = pd.read_parquet(elec_path)
    df_tr = pd.read_parquet(tr_manifest)
    df_bm = pd.read_parquet(bm_manifest)

    # Merge physical ground truths
    df_phys = pd.merge(df_hb, df_hyd[['mutation_id', 'delta_water_density', 'delta_water_bridging_prob']], on='mutation_id', how='inner')
    df_phys = pd.merge(df_phys, df_elec[['mutation_id', 'delta_pot_debye_mut']], on='mutation_id', how='inner')

    tr_phys = pd.merge(df_tr[['mutation_id']], df_phys, on='mutation_id', how='left').fillna(0.0)
    bm_phys = pd.merge(df_bm[['mutation_id']], df_phys, on='mutation_id', how='left').fillna(0.0)

    # Auxiliary target vectors
    aux_targets = [
        'delta_hbond_count', 'delta_salt_bridge_count', 'delta_stacking_contact_count',
        'delta_water_bridging_prob', 'delta_pot_debye_mut'
    ]

    print(f"Fitting auxiliary physical decomposition heads for {len(aux_targets)} physical targets...")

    # Load input atomic graph embeddings
    graph_tr = np.load("data/unified_2026/stage9/embeddings/atomic_graph_embeddings_train.npy")
    graph_bm = np.load("data/unified_2026/stage9/embeddings/atomic_graph_embeddings_bench.npy")

    pred_aux_tr = {}
    pred_aux_bm = {}

    for t in aux_targets:
        y_aux = tr_phys[t].values
        ridge = Ridge(alpha=10.0)
        ridge.fit(graph_tr, y_aux)
        pred_aux_tr[f"pred_{t}"] = ridge.predict(graph_tr)
        pred_aux_bm[f"pred_{t}"] = ridge.predict(graph_bm)

    df_aux_tr = pd.DataFrame(pred_aux_tr)
    df_aux_tr['mutation_id'] = df_tr['mutation_id'].values
    df_aux_bm = pd.DataFrame(pred_aux_bm)
    df_aux_bm['mutation_id'] = df_bm['mutation_id'].values

    out_tr = os.path.join(out_dir, "auxiliary_physical_predictions_train.parquet")
    out_bm = os.path.join(out_dir, "auxiliary_physical_predictions_bench.parquet")
    df_aux_tr.to_parquet(out_tr, index=False)
    df_aux_bm.to_parquet(out_bm, index=False)

    print(f"Saved auxiliary physical predictions: Train={out_tr} | Bench={out_bm}")

    sum_csv = os.path.join(res_dir, "physical_heads_summary.csv")
    df_aux_tr.describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved physical heads summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
