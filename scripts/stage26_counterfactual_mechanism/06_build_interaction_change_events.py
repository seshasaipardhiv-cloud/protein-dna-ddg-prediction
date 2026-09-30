"""
Stage 26 - Step 06: Build Interaction Change Events
===================================================
Assembles the 37-dimensional structured interaction change representation:
  - Created edges (7 dim)
  - Destroyed edges (7 dim)
  - Strengthened edges (7 dim)
  - Weakened edges (7 dim)
  - Delta edges (7 dim)
  - Geometric shift (1 dim)
  - Chemical change (1 dim)
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.local_interaction_graph import assemble_interaction_event_features

def build_interaction_change_events():
    print("=" * 80)
    print("STAGE 26 - STEP 06: BUILD INTERACTION CHANGE EVENTS")
    print("=" * 80)

    diff_data = np.load("data/stage26/graph_differences.npz")

    dict_train = {
        'created_edges': diff_data['created_train'],
        'destroyed_edges': diff_data['destroyed_train'],
        'strengthened_edges': diff_data['strengthened_train'],
        'weakened_edges': diff_data['weakened_train'],
        'delta_edges': diff_data['delta_edges_train'],
        'geom_shift': diff_data['geom_shift_train'],
        'chem_change': diff_data['chem_change_train']
    }

    dict_bench = {
        'created_edges': diff_data['created_bench'],
        'destroyed_edges': diff_data['destroyed_bench'],
        'strengthened_edges': diff_data['strengthened_bench'],
        'weakened_edges': diff_data['weakened_bench'],
        'delta_edges': diff_data['delta_edges_bench'],
        'geom_shift': diff_data['geom_shift_bench'],
        'chem_change': diff_data['chem_change_bench']
    }

    events_train = assemble_interaction_event_features(dict_train)
    events_bench = assemble_interaction_event_features(dict_bench)

    out_file = "data/stage26/interaction_events.npz"
    np.savez_compressed(
        out_file,
        events_train=events_train,
        events_bench=events_bench
    )

    print(f"Saved interaction change events to {out_file}:")
    print(f"  Train: shape={events_train.shape}, mean magnitude={np.mean(np.abs(events_train)):.4f}")
    print(f"  Bench: shape={events_bench.shape}, mean magnitude={np.mean(np.abs(events_bench)):.4f}")
    print("Step 06 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_interaction_change_events()
