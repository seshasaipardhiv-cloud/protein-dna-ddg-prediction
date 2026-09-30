"""
Stage 33 — Step 03: Fit State Potential Model (5-Fold GroupKFold & Benchmark)
=============================================================================
Trains:
1. Shared state encoder and scalar potential head Phi(state)
2. Generates strict out-of-fold potential differences DeltaPhi_OOF
3. Fits full training model and predicts benchmark potential differences DeltaPhi_bench
4. Saves:
   - data/stage33/oof_potentials.npz
   - data/stage33/bench_potentials.npz
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage33 import (
    SharedStateEncoder,
    StatePotentialHead,
    compute_potential_difference,
)


def train_potential_model(
    wt_vectors: np.ndarray,
    mut_vectors: np.ndarray,
    y_targets: np.ndarray,
    pairs: list = None,
    lambda_pair: float = 0.25,
    seed: int = 42,
    epochs: int = 40,
    lr: float = 0.01,
):
    encoder = SharedStateEncoder(in_dim=112, hidden_dim=64, latent_dim=32, seed=seed)
    head = StatePotentialHead(latent_dim=32, hidden_dim=16, seed=seed + 1)

    Z_wt = encoder.forward(wt_vectors)
    Z_mut = encoder.forward(mut_vectors)

    head.fit_from_targets(
        Z_wt,
        Z_mut,
        y_targets,
        pairs=pairs,
        lambda_pair=lambda_pair,
        learning_rate=lr,
        n_epochs=epochs,
    )

    return encoder, head


def main():
    print("=" * 80)
    print("STAGE 33 — STEP 03: FIT STATE POTENTIAL MODEL")
    print("=" * 80)

    os.makedirs("data/stage33", exist_ok=True)

    # 1. Load Molecular States
    states_train = np.load("data/stage31/molecular_states_train.npz")
    states_bench = np.load("data/stage31/molecular_states_bench.npz")
    wt_train = states_train['wt_vectors']
    mut_train = states_train['mut_vectors']
    wt_bench = states_bench['wt_vectors']
    mut_bench = states_bench['mut_vectors']

    oof_data = np.load("data/stage33/oof_targets_and_pairs.npz")
    y_true_train = oof_data['y_true']
    folds_train = oof_data['folds']
    pair_i = oof_data['pair_i']
    pair_j = oof_data['pair_j']
    pair_rel_target = oof_data['pair_rel_target']
    print(f"  ✓ Loaded {len(pair_i)} within-complex mutation pairs for relative energy regularization")

    # 2. 5-Fold GroupKFold Cross-Validation
    print("\nRunning 5-fold GroupKFold cross-validation on training complexes...")
    unique_folds = np.unique(folds_train)
    oof_delta_phi = np.zeros(len(y_true_train), dtype=np.float32)
    oof_phi_wt = np.zeros(len(y_true_train), dtype=np.float32)
    oof_phi_mut = np.zeros(len(y_true_train), dtype=np.float32)

    for f in unique_folds:
        val_mask = (folds_train == f)
        tr_mask = ~val_mask

        # Map training indices for pairs within this fold
        tr_indices = np.where(tr_mask)[0]
        idx_map = {orig_idx: new_idx for new_idx, orig_idx in enumerate(tr_indices)}
        fold_pairs = [
            (idx_map[pi], idx_map[pj], prel)
            for pi, pj, prel in zip(pair_i, pair_j, pair_rel_target)
            if pi in idx_map and pj in idx_map
        ]

        enc_fold, head_fold = train_potential_model(
            wt_vectors=wt_train[tr_mask],
            mut_vectors=mut_train[tr_mask],
            y_targets=y_true_train[tr_mask],
            pairs=fold_pairs,
            lambda_pair=0.25,
            seed=42 + int(f),
        )

        # Predict on validation fold
        z_wt_val = enc_fold.forward(wt_train[val_mask])
        z_mut_val = enc_fold.forward(mut_train[val_mask])

        p_wt_val = head_fold.compute_potential_batch(z_wt_val)
        p_mut_val = head_fold.compute_potential_batch(z_mut_val)
        d_phi_val = compute_potential_difference(p_wt_val, p_mut_val)

        oof_phi_wt[val_mask] = p_wt_val
        oof_phi_mut[val_mask] = p_mut_val
        oof_delta_phi[val_mask] = d_phi_val

        val_sse = np.sum((y_true_train[val_mask] - d_phi_val) ** 2)
        print(f"  Fold {f}: N={np.sum(val_mask)}, Val SSE = {val_sse:.4f}, Pairs = {len(fold_pairs)}")

    total_oof_sse = np.sum((y_true_train - oof_delta_phi) ** 2)
    corr_oof = np.corrcoef(y_true_train, oof_delta_phi)[0, 1]
    print(f"\nTotal OOF Potential Difference SSE: {total_oof_sse:.4f}, Pearson r: {corr_oof:.4f}")

    np.savez_compressed(
        "data/stage33/oof_potentials.npz",
        phi_wt=oof_phi_wt,
        phi_mut=oof_phi_mut,
        delta_phi=oof_delta_phi,
    )

    # 3. Train Full Model on All Training Data
    print(f"\nTraining full state potential model on all N=850 training mutations and {len(pair_i)} pairs...")
    full_pairs = list(zip(pair_i, pair_j, pair_rel_target))
    full_enc, full_head = train_potential_model(
        wt_vectors=wt_train,
        mut_vectors=mut_train,
        y_targets=y_true_train,
        pairs=full_pairs,
        lambda_pair=0.25,
        seed=42,
    )

    # 4. Predict on Benchmark Set (N=976, 93 unseen complexes)
    print("Evaluating full model on unseen benchmark complexes...")
    z_wt_bench = full_enc.forward(wt_bench)
    z_mut_bench = full_enc.forward(mut_bench)

    p_wt_bench = full_head.compute_potential_batch(z_wt_bench)
    p_mut_bench = full_head.compute_potential_batch(z_mut_bench)
    d_phi_bench = compute_potential_difference(p_wt_bench, p_mut_bench)

    np.savez_compressed(
        "data/stage33/bench_potentials.npz",
        phi_wt=p_wt_bench,
        phi_mut=p_mut_bench,
        delta_phi=d_phi_bench,
    )

    print(f"  ✓ Saved benchmark potentials: N={len(d_phi_bench)}")
    print(f"  ✓ Mean benchmark DeltaPhi: {np.mean(d_phi_bench):.4f}, std: {np.std(d_phi_bench):.4f}")
    print("\nStep 03 completed successfully.\n")


if __name__ == "__main__":
    main()
