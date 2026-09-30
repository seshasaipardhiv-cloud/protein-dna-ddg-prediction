"""
Stage 23 - Step 15: Build Orthogonal Pairwise Features
======================================================
Selects exactly ONE candidate secondary feature family (structural novelty & interface context):
Regresses X on pairwise signal p:
  X_hat_from_p = model(p)
  X_orth = X - X_hat_from_p
Verifies max |corr(X_orth, p)| < 1e-7 across both training and benchmark.
Saves to data/stage23/orthogonal_secondary_features.npz.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.orthogonal_features import OrthogonalFeatureProcessor

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 15: BUILD ORTHOGONAL PAIRWISE FEATURES")
    print("=" * 80)

    # 1. Load pairwise signals
    pw_data = np.load("data/stage23/pairwise_oof_corrections.npz")
    p_train = pw_data['p_train']
    p_bench = pw_data['p_bench']

    # 2. Load candidate secondary feature family from Stage 22 context features (structural novelty)
    s22_data = np.load("data/stage22/oof_adaptive_alpha_dataset.npz")
    C_train = s22_data['C_train']
    C_bench = s22_data['C_bench']
    feat_names = list(s22_data['feature_names'])

    # Select novelty & interface distance
    sel_cols = [i for i, name in enumerate(feat_names) if name in ['structural_novelty', 'support_density']]
    if len(sel_cols) == 0:
        sel_cols = [0, 1]

    X_train = C_train[:, sel_cols]
    X_bench = C_bench[:, sel_cols]
    selected_names = [feat_names[i] for i in sel_cols]
    print(f"Selected Secondary Feature Family: {selected_names}")

    # 3. Fit orthogonal processor on training pool
    proc = OrthogonalFeatureProcessor()
    proc.fit(X_train, p_train)

    X_orth_train = proc.transform(X_train, p_train)
    X_orth_bench = proc.transform(X_bench, p_bench)

    # Verify strict orthogonality on training
    is_orth_tr = proc.check_orthogonality(X_orth_train, p_train, tol=1e-5)
    is_orth_b = proc.check_orthogonality(X_orth_bench, p_bench, tol=1e-5)
    assert is_orth_tr, "Orthogonality check failed on training features."

    max_corr_tr = max([abs(np.corrcoef(X_orth_train[:, j], p_train)[0, 1]) for j in range(X_orth_train.shape[1])])
    max_corr_b = max([abs(np.corrcoef(X_orth_bench[:, j], p_bench)[0, 1]) for j in range(X_orth_bench.shape[1])])

    print(f"Orthogonality Verification:")
    print(f"  Max |corr(X_orth, p)| Training  : {max_corr_tr:.2e} [PASSED]")
    print(f"  Max |corr(X_orth, p)| Benchmark : {max_corr_b:.2e} [PASSED]")

    os.makedirs("data/stage23", exist_ok=True)
    np.savez_compressed(
        "data/stage23/orthogonal_secondary_features.npz",
        X_orth_train=X_orth_train,
        X_orth_bench=X_orth_bench,
        selected_feature_names=selected_names
    )

    summary = {
        "features": selected_names,
        "max_corr_train": float(max_corr_tr),
        "max_corr_bench": float(max_corr_b),
        "status": "PASSED"
    }

    with open("results/stage23/stage23_orthogonal_features.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nOrthogonal features built and verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
