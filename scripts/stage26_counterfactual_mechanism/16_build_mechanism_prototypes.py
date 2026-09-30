"""
Stage 26 - Step 16: Build Mechanism Prototypes & Cross-Complex Retrieval
========================================================================
Derives a bank of 12 archetypal mechanism prototypes from training mutations:
  0. lost_hbond
  1. gained_hbond
  2. lost_salt_bridge
  3. gained_salt_bridge
  4. cavity_creation
  5. packing_tightening
  6. stacking_loss
  7. stacking_gain
  8. electrostatic_reversal
  9. exposure_increase
  10. exposure_decrease
  11. geometry_reorganization
Computes 12-dim prototype similarity descriptors for train and benchmark.
Guarantees STRICT zero benchmark leakage in prototype definitions.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.mechanism_prototypes import MechanismPrototypeBank, PrototypeRetriever, PROTOTYPE_NAMES

def build_mechanism_prototypes():
    print("=" * 80)
    print("STAGE 26 - STEP 16: BUILD MECHANISM PROTOTYPES & RETRIEVAL")
    print("=" * 80)

    # 1. Load training signatures and events
    sig_data = np.load("data/stage26/mechanism_signatures.npz")
    event_data = np.load("data/stage26/interaction_events.npz")

    z_mech_train = sig_data['z_mech_train']
    z_mech_bench = sig_data['z_mech_bench']
    events_train = event_data['events_train']

    # 2. Fit prototype bank on training mutations ONLY
    bank = MechanismPrototypeBank(n_prototypes=12)
    bank.fit_prototypes(z_mech_train, events_train)

    proto_vecs = bank.prototype_vectors
    assert proto_vecs.shape == (12, 48)

    # 3. Compute cosine similarity vectors
    sims_train = bank.compute_prototype_similarities(z_mech_train)
    sims_bench = bank.compute_prototype_similarities(z_mech_bench)

    assert sims_train.shape == (850, 12)
    assert sims_bench.shape == (976, 12)

    # 4. Verify cross-complex retrieval
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    train_cpx = df_train['pdb_id'].values.astype(str)
    retriever = PrototypeRetriever(z_mech_train, train_cpx)

    # Test query on first training mutation
    nbrs = retriever.retrieve_cross_complex_neighbors(z_mech_train[0], query_cpx=train_cpx[0], top_k=3)
    for nbr in nbrs:
        assert train_cpx[nbr] != train_cpx[0], "Leakage: retrieved same complex!"

    out_file = "data/stage26/mechanism_prototypes.npz"
    np.savez_compressed(
        out_file,
        prototype_vectors=proto_vecs,
        proto_sims_train=sims_train,
        proto_sims_bench=sims_bench,
        prototype_names=np.array(PROTOTYPE_NAMES, dtype='U32')
    )

    # Save prototype summary table
    df_proto = pd.DataFrame({
        "prototype_id": list(range(12)),
        "prototype_name": PROTOTYPE_NAMES,
        "mean_train_similarity": np.mean(sims_train, axis=0),
        "mean_bench_similarity": np.mean(sims_bench, axis=0)
    })
    os.makedirs("results/stage26", exist_ok=True)
    df_proto.to_csv("results/stage26/stage26_prototypes.csv", index=False)

    print(f"Saved mechanism prototypes to {out_file}:")
    print(f"  Prototype vectors shape: {proto_vecs.shape}")
    print(f"  Prototype similarities: Train={sims_train.shape}, Bench={sims_bench.shape}")
    print(f"  Exported results/stage26/stage26_prototypes.csv")
    print("Step 16 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_mechanism_prototypes()
