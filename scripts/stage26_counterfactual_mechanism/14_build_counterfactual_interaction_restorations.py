"""
Stage 26 - Step 14: Build Counterfactual Interaction Restorations
=================================================================
For interactions destroyed by mutation:
  restores the WT interaction in the MUT context.
For interactions created by mutation:
  removes the newly created interaction.
Constructs counterfactual restoration feature vectors.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.counterfactual_engine import CounterfactualRestorer

def build_counterfactual_restorations():
    print("=" * 80)
    print("STAGE 26 - STEP 14: BUILD COUNTERFACTUAL INTERACTION RESTORATIONS")
    print("=" * 80)

    diffs = np.load("data/stage26/graph_differences.npz")
    events = np.load("data/stage26/interaction_events.npz")

    restorer = CounterfactualRestorer()

    rest_feats_train = restorer.compute_restoration_features(
        events['events_train'],
        diffs['destroyed_train']
    )
    rest_feats_bench = restorer.compute_restoration_features(
        events['events_bench'],
        diffs['destroyed_bench']
    )

    out_file = "data/stage26/counterfactual_restorations.npz"
    np.savez_compressed(
        out_file,
        rest_feats_train=rest_feats_train,
        rest_feats_bench=rest_feats_bench
    )

    print(f"Saved counterfactual restoration features to {out_file}:")
    print(f"  Train: shape={rest_feats_train.shape}, mean restoration magnitude={np.mean(rest_feats_train):.4f}")
    print(f"  Bench: shape={rest_feats_bench.shape}, mean restoration magnitude={np.mean(rest_feats_bench):.4f}")
    print("Step 14 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_counterfactual_restorations()
