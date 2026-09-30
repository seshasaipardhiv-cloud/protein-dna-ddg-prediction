"""
Stage 25 - Step 07: Run Mutation Preservation Test
==================================================
Tests whether mutations with identical/similar transformation chemistry across
different complexes have preserved and aligned representations before vs after invariance.
Saves to results/stage25/stage25_mutation_preservation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.invariance_probes import compute_mutation_preservation

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 07: RUN MUTATION PRESERVATION TEST")
    print("=" * 80)

    data_feat = np.load("data/stage25/stage25_features_train.npz", allow_pickle=True)
    X_raw = data_feat['X']
    complexes = data_feat['complexes']
    keys = data_feat['keys']

    # Extract transformation mutation type (e.g. "K->A") from canonical key
    # canonical_mutation_key format: e.g. "PDB_CHAIN_WTPOSMUT"
    mut_types = []
    for k in keys:
        parts = k.split('_')
        if len(parts) >= 3:
            mut_code = parts[-1]
            # e.g. "K148A" -> "K->A"
            if len(mut_code) >= 2:
                wt = mut_code[0]
                mut = mut_code[-1]
                mut_types.append(f"{wt}->{mut}")
            else:
                mut_types.append(mut_code)
        else:
            mut_types.append(k)
    mut_types = np.array(mut_types)

    data_oof = np.load("data/stage25/stage25_oof_embeddings.npz")
    H_oof = data_oof['H_oof']

    print("Evaluating cross-complex representation similarity for matching mutation types...")
    pres_raw = compute_mutation_preservation(X_raw, mut_types, complexes)
    pres_inv = compute_mutation_preservation(H_oof, mut_types, complexes)

    print(f"  Raw features  : same-mut cross-cpx sim = {pres_raw['mean_same_mutation_cross_cpx_sim']:.4f}, diff-mut = {pres_raw['mean_diff_mutation_cross_cpx_sim']:.4f}, margin = {pres_raw['preservation_margin']:.4f}")
    print(f"  Invariant rep : same-mut cross-cpx sim = {pres_inv['mean_same_mutation_cross_cpx_sim']:.4f}, diff-mut = {pres_inv['mean_diff_mutation_cross_cpx_sim']:.4f}, margin = {pres_inv['preservation_margin']:.4f}")

    results = {
        "raw_features": pres_raw,
        "invariant_representation": pres_inv,
        "margin_improvement": pres_inv['preservation_margin'] - pres_raw['preservation_margin']
    }

    with open("results/stage25/stage25_mutation_preservation.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("\nMutation preservation test completed and saved to results/stage25/stage25_mutation_preservation.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()
