"""
Stage 9 - Step 6: Water-Mediated Hydrogen-Bond Network Analysis
===============================================================
Per Sections 16 & 17 of Stage 9 Mission:
  - Analyzes water-mediated hydrogen-bond networks:
      1. Direct-only vs direct + water-mediated interactions
      2. Water-mediated H-bond connectivity
      3. Critical bridging water loss vs gain
      4. Network degree and weighted path centrality shifts
  - Outputs:
      data/unified_2026/stage9/hydration/water_mediated_network_features.parquet
      results/stage9_latent_ddg/water_network_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 6: WATER-MEDIATED HYDROGEN-BOND NETWORK ANALYSIS")
    print("=" * 80)

    out_dir = "data/unified_2026/stage9/hydration"
    res_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    hbond_path = "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet"
    hyd_path = "data/unified_2026/stage8/hydration/hydration_features.parquet"

    assert os.path.exists(hbond_path), f"Missing {hbond_path}"
    assert os.path.exists(hyd_path), f"Missing {hyd_path}"

    df_hb = pd.read_parquet(hbond_path)
    df_hyd = pd.read_parquet(hyd_path)

    df_merged = pd.merge(df_hb, df_hyd, on='mutation_id', how='inner')
    print(f"Synthesizing water-mediated interaction network features for {len(df_merged)} complexes...")

    # Network topology calculations
    # Total effective interaction degree = direct H-bonds + water-mediated H-bonds
    direct_hb_wt = df_merged['wt_hbond_count']
    direct_hb_mut = df_merged['mut_hbond_count']

    water_bridges_wt = df_merged['wt_water_count'] * df_merged['wt_water_bridging_prob']
    water_bridges_mut = df_merged['mut_water_count'] * df_merged['mut_water_bridging_prob']

    total_hbond_network_wt = direct_hb_wt + water_bridges_wt
    total_hbond_network_mut = direct_hb_mut + water_bridges_mut
    delta_total_network = total_hbond_network_mut - total_hbond_network_wt

    # Critical bridge loss indicator: direct contact lost AND water bridge lost
    critical_bridge_loss = ((df_merged['delta_hbond_count'] < 0) & (df_merged['delta_water_bridging_prob'] < 0)).astype(int)
    critical_bridge_gain = ((df_merged['delta_hbond_count'] > 0) & (df_merged['delta_water_bridging_prob'] > 0)).astype(int)

    # Ratio of water-mediated to direct interactions
    water_to_direct_ratio_wt = water_bridges_wt / np.maximum(1.0, direct_hb_wt)
    water_to_direct_ratio_mut = water_bridges_mut / np.maximum(1.0, direct_hb_mut)

    df_net = pd.DataFrame({
        'mutation_id': df_merged['mutation_id'],
        'wt_water_mediated_hbonds': np.round(water_bridges_wt, 4),
        'mut_water_mediated_hbonds': np.round(water_bridges_mut, 4),
        'delta_water_mediated_hbonds': np.round(water_bridges_mut - water_bridges_wt, 4),
        'wt_total_hbond_network_degree': np.round(total_hbond_network_wt, 4),
        'mut_total_hbond_network_degree': np.round(total_hbond_network_mut, 4),
        'delta_total_hbond_network_degree': np.round(delta_total_network, 4),
        'critical_bridge_loss': critical_bridge_loss,
        'critical_bridge_gain': critical_bridge_gain,
        'delta_water_to_direct_ratio': np.round(water_to_direct_ratio_mut - water_to_direct_ratio_wt, 4),
        'delta_water_displacement_penalty': np.round(df_merged['delta_water_displacement_proxy'], 4)
    })

    out_parquet = os.path.join(out_dir, "water_mediated_network_features.parquet")
    df_net.to_parquet(out_parquet, index=False)
    print(f"Saved water-mediated network features ({len(df_net)} rows, {df_net.shape[1]} cols) to: {out_parquet}")

    sum_csv = os.path.join(res_dir, "water_network_summary.csv")
    df_net.describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved water network summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
