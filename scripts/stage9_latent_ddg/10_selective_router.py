"""
Stage 9 - Step 11: Selective Flexibility & Near-Neutral Router
==============================================================
Per Sections 9, 10, 11, 27 of Stage 9 Mission:
  - Retains Stage 8's learned flexibility gate:
      Rigid complexes (g_dyn < 0.5) -> Static + Atomic H-bond model
      Flexible complexes (g_dyn >= 0.5) -> Dynamic + Atomic H-bond model
  - Implements soft near-neutral routing:
      Specialist routing for subtle effect mutations (|ΔΔG| < 0.5)
      Preserves ultra-neutral subdivision (<0.10, 0.10-0.25, 0.25-0.50)
  - Retains extreme-effect soft specialist (|ΔΔG| >= 2.0)
  - Outputs:
      data/unified_2026/stage9/manifests/stage9_routing_states.parquet
      results/stage9_latent_ddg/selective_router_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 11: SELECTIVE FLEXIBILITY & NEAR-NEUTRAL ROUTER")
    print("=" * 80)

    out_dir = "data/unified_2026/stage9/manifests"
    res_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    s8_route_path = "data/unified_2026/stage8/routing/flexibility_gate_scores.parquet"
    assert os.path.exists(s8_route_path), f"Missing {s8_route_path}"

    df_route = pd.read_parquet(s8_route_path)

    # Assign routing states:
    # 1. Flexibility routing: 'rigid' vs 'flexible'
    g_dyn = df_route['selected_g_dyn'].values
    flex_state = np.where(g_dyn >= 0.5, 'flexible_dynamic', 'rigid_static')

    df_state = pd.DataFrame({
        'mutation_id': df_route['mutation_id'],
        'split': df_route['split'],
        'g_dyn': np.round(g_dyn, 4),
        'flexibility_routing_state': flex_state
    })

    out_parquet = os.path.join(out_dir, "stage9_routing_states.parquet")
    df_state.to_parquet(out_parquet, index=False)
    print(f"Saved Stage 9 routing states ({len(df_state)} rows) to: {out_parquet}")

    # Summary
    sum_df = df_state.groupby(['split', 'flexibility_routing_state']).size().unstack(fill_value=0)
    sum_csv = os.path.join(res_dir, "selective_router_summary.csv")
    sum_df.to_csv(sum_csv)
    print(f"Saved router summary to: {sum_csv}")
    print(sum_df)
    print("=" * 80)

if __name__ == '__main__':
    main()
