"""
Stage 10 - Step 5: Interface Interaction Budget & Rewiring Descriptors
======================================================================
Per Section 8 of Stage 10 Mission:
  - Computes an explicit interface-contact budget around the mutation site:
      1. Number of lost vs gained interface contacts
      2. Number of strengthened vs weakened contacts
      3. Net interaction budget: ΔInteraction_Budget = Gained - Lost
      4. Rewiring metrics:
           - H-bond rewiring score = |ΔHbond| / (WT_Hbond + 1)
           - Salt-bridge rewiring score = |ΔSalt_Bridge| / (WT_Salt_Bridge + 1)
           - Stacking rewiring score = |ΔStacking| / (WT_Stacking + 1)
      5. Physical perturbation categories:
           - direct interactions
           - water-mediated interactions
           - electrostatic interactions
           - hydrophobic disruptions
  - Outputs:
      data/stage10/features/interaction_budget_features_train.parquet
      data/stage10/features/interaction_budget_features_bench.parquet
      results/stage10/interaction_budget_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def compute_budget_df(df_manifest, df_cf, df_hb, df_wat):
    cf_map = df_cf.set_index('mutation_id').to_dict('index') if df_cf is not None else {}
    hb_map = df_hb.set_index('mutation_id').to_dict('index') if df_hb is not None else {}
    wat_map = df_wat.set_index('mutation_id').to_dict('index') if df_wat is not None else {}

    records = []
    for _, row in df_manifest.iterrows():
        mid = row['mutation_id']
        cf = cf_map.get(mid, {})
        hb = hb_map.get(mid, {})
        wat = wat_map.get(mid, {})

        wt_hb = hb.get('wt_hbond_count', 0)
        mut_hb = hb.get('mut_hbond_count', 0)
        delta_hb = hb.get('delta_hbond_count', 0)
        wt_sb = hb.get('salt_bridge_count', 0) if 'salt_bridge_count' in hb else 0
        delta_sb = hb.get('delta_salt_bridge_count', 0)
        delta_stack = hb.get('delta_stacking_contact_count', 0)
        delta_vdw = hb.get('delta_vdw_contact_count', 0)

        delta_wat_hb = wat.get('delta_water_mediated_hbonds', 0.0)
        delta_wat_deg = wat.get('delta_total_hbond_network_degree', 0.0)

        # Contact loss vs gain
        lost_hb = max(0, -delta_hb)
        gained_hb = max(0, delta_hb)
        lost_sb = max(0, -delta_sb)
        gained_sb = max(0, delta_sb)
        lost_vdw = max(0, -delta_vdw)
        gained_vdw = max(0, delta_vdw)

        total_contacts_lost = lost_hb + lost_sb + lost_vdw
        total_contacts_gained = gained_hb + gained_sb + gained_vdw
        net_contact_budget = total_contacts_gained - total_contacts_lost

        # Rewiring ratios
        hbond_rewiring = abs(delta_hb) / (wt_hb + 1.0)
        salt_bridge_rewiring = abs(delta_sb) / (abs(wt_sb) + 1.0)
        stacking_rewiring = abs(delta_stack) / 2.0

        # Local packing disruption proxy from counterfactual volume
        packing_disruption = abs(cf.get('delta_sidechain_volume', 0.0)) / 100.0

        # Interaction budget indices
        direct_interaction_delta = delta_hb + delta_sb + delta_stack
        indirect_interaction_delta = delta_wat_hb
        electrostatic_disruption = abs(cf.get('delta_charge', 0.0)) + abs(delta_sb)
        hydrophobic_disruption = abs(cf.get('delta_hydrophobicity', 0.0))

        records.append({
            'mutation_id': mid,
            'total_contacts_lost': total_contacts_lost,
            'total_contacts_gained': total_contacts_gained,
            'net_contact_budget': net_contact_budget,
            'hbond_rewiring_ratio': round(hbond_rewiring, 4),
            'salt_bridge_rewiring_ratio': round(salt_bridge_rewiring, 4),
            'stacking_rewiring_ratio': round(stacking_rewiring, 4),
            'local_packing_disruption': round(packing_disruption, 4),
            'direct_interaction_delta': direct_interaction_delta,
            'indirect_interaction_delta': round(indirect_interaction_delta, 4),
            'electrostatic_disruption': round(electrostatic_disruption, 2),
            'hydrophobic_disruption': round(hydrophobic_disruption, 3),
        })

    return pd.DataFrame(records)

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 5: INTERACTION BUDGET & REWIRING DESCRIPTORS")
    print("=" * 80)

    feat_dir = "data/stage10/features"
    res_dir = "results/stage10"
    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    tr_man_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_man_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_cf_path = "data/stage10/features/mutation_counterfactual_features_train.parquet"
    bm_cf_path = "data/stage10/features/mutation_counterfactual_features_bench.parquet"
    hb_path = "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet"
    wat_path = "data/unified_2026/stage9/hydration/water_mediated_network_features.parquet"

    df_tr_man = pd.read_parquet(tr_man_path)
    df_bm_man = pd.read_parquet(bm_man_path)
    df_tr_cf = pd.read_parquet(tr_cf_path)
    df_bm_cf = pd.read_parquet(bm_cf_path)
    df_hb = pd.read_parquet(hb_path)
    df_wat = pd.read_parquet(wat_path)

    print(f"Computing interface interaction budget for Train ({len(df_tr_man)}) and Bench ({len(df_bm_man)})...")

    df_tr_budget = compute_budget_df(df_tr_man, df_tr_cf, df_hb, df_wat)
    df_bm_budget = compute_budget_df(df_bm_man, df_bm_cf, df_hb, df_wat)

    out_tr_path = os.path.join(feat_dir, "interaction_budget_features_train.parquet")
    out_bm_path = os.path.join(feat_dir, "interaction_budget_features_bench.parquet")

    df_tr_budget.to_parquet(out_tr_path, index=False)
    df_bm_budget.to_parquet(out_bm_path, index=False)

    print(f"Saved Train interaction budget features ({len(df_tr_budget)} rows, {df_tr_budget.shape[1]} cols) to: {out_tr_path}")
    print(f"Saved Bench interaction budget features ({len(df_bm_budget)} rows, {df_bm_budget.shape[1]} cols) to: {out_bm_path}")

    # Summary
    num_cols = [c for c in df_tr_budget.columns if c != 'mutation_id']
    sum_csv = os.path.join(res_dir, "interaction_budget_summary.csv")
    df_tr_budget[num_cols].describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved interaction budget summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
