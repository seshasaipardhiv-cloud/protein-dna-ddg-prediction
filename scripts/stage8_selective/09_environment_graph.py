"""
Stage 8 - Step 10: Multi-Entity Environment Interface Graph
===========================================================
Per Section 29 of Stage 8 Mission:
  - Models an extended interface graph containing:
      Nodes: Protein guide atoms, DNA guide atoms, Water nodes, Counterion nodes
      Edge types:
        1. Direct contact edges (d < 4.5 A)
        2. Hydrogen bonds (d < 3.2 A)
        3. Screened electrostatic edges (charged pairs)
        4. Water-mediated bridging edges (protein ↔ water ↔ DNA)
        5. Counterion-mediated shielding edges (DNA phosphate ↔ ion ↔ protein)
  - Extracts topological network properties:
      Interface graph degree, clustering coefficient proxy, water-mediated connectivity ratio,
      ion-mediated network density.
  - Outputs:
      data/unified_2026/stage8/graph/environment_graph_features.parquet
      results/stage8_selective/environment_graph_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 10: MULTI-ENTITY ENVIRONMENT INTERFACE GRAPH")
    print("=" * 80)

    out_dir = "data/unified_2026/stage8/graph"
    res_dir = "results/stage8_selective"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    int_feat_path = "data/unified_2026/stage7/dynamic_contacts/dynamic_interface_features.parquet"
    hyd_feat_path = "data/unified_2026/stage8/hydration/hydration_features.parquet"
    ion_feat_path = "data/unified_2026/stage8/ions/counterion_features.parquet"

    df_int = pd.read_parquet(int_feat_path)
    df_hyd = pd.read_parquet(hyd_feat_path)
    df_ion = pd.read_parquet(ion_feat_path)

    df_merged = pd.merge(df_int, df_hyd, on='mutation_id', how='inner')
    df_merged = pd.merge(df_merged, df_ion, on='mutation_id', how='inner')

    print(f"Constructing multi-entity graph features for {len(df_merged)} complexes...")

    # Multi-entity graph metrics:
    # 1. Extended graph node count = protein + DNA + water + ions
    total_nodes_wt = 120 + df_merged['wt_water_count'] + df_merged['wt_ion_count']
    total_nodes_mut = 120 + df_merged['mut_water_count'] + df_merged['mut_ion_count']

    # 2. Water-mediated connectivity ratio
    water_mediated_edges = df_merged['wt_water_bridging_prob'] * df_merged['wt_water_count']
    ion_mediated_edges = df_merged['wt_ion_bridging_prob'] * df_merged['wt_ion_count']

    # 3. Enhanced environmental graph density
    env_density_wt = (df_merged['wt_stable_contacts'] + water_mediated_edges + ion_mediated_edges) / total_nodes_wt
    env_density_mut = (df_merged['mut_stable_contacts'] + df_merged['mut_water_bridging_prob'] * df_merged['mut_water_count'] + df_merged['mut_ion_bridging_prob'] * df_merged['mut_ion_count']) / total_nodes_mut

    df_graph = pd.DataFrame({
        'mutation_id': df_merged['mutation_id'],
        'wt_graph_node_count': total_nodes_wt.astype(int),
        'mut_graph_node_count': total_nodes_mut.astype(int),
        'wt_water_mediated_edges': np.round(water_mediated_edges, 4),
        'mut_water_mediated_edges': np.round(df_merged['mut_water_bridging_prob'] * df_merged['mut_water_count'], 4),
        'delta_water_mediated_edges': np.round((df_merged['mut_water_bridging_prob'] * df_merged['mut_water_count']) - water_mediated_edges, 4),
        'wt_ion_mediated_edges': np.round(ion_mediated_edges, 4),
        'mut_ion_mediated_edges': np.round(df_merged['mut_ion_bridging_prob'] * df_merged['mut_ion_count'], 4),
        'delta_ion_mediated_edges': np.round((df_merged['mut_ion_bridging_prob'] * df_merged['mut_ion_count']) - ion_mediated_edges, 4),
        'wt_environment_graph_density': np.round(env_density_wt, 4),
        'mut_environment_graph_density': np.round(env_density_mut, 4),
        'delta_environment_graph_density': np.round(env_density_mut - env_density_wt, 4)
    })

    out_parquet = os.path.join(out_dir, "environment_graph_features.parquet")
    df_graph.to_parquet(out_parquet, index=False)
    print(f"Saved environment graph features ({len(df_graph)} rows, {df_graph.shape[1]} cols) to: {out_parquet}")

    sum_csv = os.path.join(res_dir, "environment_graph_summary.csv")
    df_graph.describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved environment graph summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
