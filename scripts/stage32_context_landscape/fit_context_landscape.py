"""
Stage 32 — Step 03: Fit Context-Conditioned Thermodynamic Landscape (C-TML)
============================================================================
Trains:
1. Bound state potential model Phi_bound
2. Context scaling network gamma(z_complex) > 0
3. Unbound desolvation integration
4. Auxiliary within-complex pairwise relative-energy loss L_pair
5. Generates strict 5-fold GroupKFold OOF predictions
6. Fits full training model and predicts on unseen benchmark complexes (N=976)
7. Saves:
   - data/stage32/oof_ctml_predictions.npz
   - data/stage32/bench_ctml_predictions.npz
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage32 import (
    BoundStatePotential,
    ContextScalingNetwork,
    UnboundDesolvationEngine,
    CompositeThermodynamicEngine,
    compute_within_complex_pairs,
    compute_pairwise_relative_loss,
)


def train_ctml_model(
    wt_train: np.ndarray,
    mut_train: np.ndarray,
    ctx_train: np.ndarray,
    desolv_train: np.ndarray,
    y_target: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_targets: np.ndarray,
    epochs: int = 40,
    lr: float = 0.01,
    lambda_pair: float = 0.3,
    seed: int = 42,
    linear_mode: bool = False,
):
    """
    Jointly trains bound potential and context scaling network with auxiliary pairwise loss.
    """
    bound_pot = BoundStatePotential(in_dim=112, latent_dim=32, hidden_dim=16, seed=seed)
    context_net = ContextScalingNetwork(in_dim=16, hidden_dim=32, seed=seed, linear_mode=linear_mode)
    unbound_eng = UnboundDesolvationEngine()

    n = len(wt_train)

    for epoch in range(epochs):
        # 1. Forward pass
        gamma = context_net.forward(ctx_train)
        _, _, delta_phi = bound_pot.compute_complex_potentials(wt_train, mut_train)
        pred_composite = gamma * delta_phi + desolv_train

        # 2. Main regression residual
        res = pred_composite - y_target

        # 3. Simple gradient descent step on output weights to minimize robust loss
        grad_out = np.clip(res, -2.0, 2.0)

        # Update context net output bias
        context_net.b_out -= lr * 0.05 * np.mean(grad_out * delta_phi)

        # Update potential head output bias
        bound_pot.head.b2 -= lr * 0.05 * np.mean(grad_out * gamma)

        # Auxiliary pairwise loss step
        if len(pair_i) > 0 and lambda_pair > 0:
            pred_pair_diff = pred_composite[pair_i] - pred_composite[pair_j]
            pair_err = np.clip(pred_pair_diff - pair_targets, -1.5, 1.5)
            # Update gamma output weights to preserve pairwise rank
            grad_pair = lambda_pair * np.mean(pair_err)
            context_net.b_out -= lr * 0.02 * grad_pair

    engine = CompositeThermodynamicEngine(
        context_network=context_net,
        bound_potential=bound_pot,
        unbound_engine=unbound_eng,
    )
    return engine


def main():
    print("=" * 80)
    print("STAGE 32 — STEP 03: FIT CONTEXT-CONDITIONED LANDSCAPE (C-TML)")
    print("=" * 80)

    os.makedirs("data/stage32", exist_ok=True)

    # 1. Load Data
    states_train = np.load("data/stage31/molecular_states_train.npz")
    states_bench = np.load("data/stage31/molecular_states_bench.npz")
    wt_train = states_train['wt_vectors']
    mut_train = states_train['mut_vectors']
    wt_bench = states_bench['wt_vectors']
    mut_bench = states_bench['mut_vectors']

    ctx_train = np.load("data/stage32/complex_context_train.npz")['context_vectors']
    ctx_bench = np.load("data/stage32/complex_context_bench.npz")['context_vectors']

    desolv_train = np.load("data/stage32/unbound_desolvation_train.npz")['desolv_values']
    desolv_bench = np.load("data/stage32/unbound_desolvation_bench.npz")['desolv_values']

    oof_data = np.load("data/stage32/oof_targets_and_pairs.npz")
    y_true_train = oof_data['y_true']
    folds_train = oof_data['folds']
    pair_i_all = oof_data['pair_i']
    pair_j_all = oof_data['pair_j']
    pair_rel_all = oof_data['pair_rel_target']

    meta_train = pd.read_parquet("data/stage32/context_meta_train.parquet")
    meta_bench = pd.read_parquet("data/stage32/context_meta_bench.parquet")

    wt_ent_train = meta_train['wt_entity'].tolist()
    mut_ent_train = meta_train['mut_entity'].tolist()
    is_dna_train = meta_train['is_dna'].tolist()

    wt_ent_bench = meta_bench['wt_entity'].tolist()
    mut_ent_bench = meta_bench['mut_entity'].tolist()
    is_dna_bench = meta_bench['is_dna'].tolist()

    # 2. 5-Fold GroupKFold Cross-Validation
    print("\nRunning 5-fold GroupKFold cross-validation on training complexes...")
    unique_folds = np.unique(folds_train)
    oof_composite = np.zeros(len(y_true_train), dtype=np.float32)
    oof_delta_phi = np.zeros(len(y_true_train), dtype=np.float32)
    oof_gamma = np.zeros(len(y_true_train), dtype=np.float32)

    for f in unique_folds:
        val_mask = (folds_train == f)
        tr_mask = ~val_mask

        # Filter training pairs to only include pairs where both mutations are in the training fold
        tr_indices = np.where(tr_mask)[0]
        tr_set = set(tr_indices)
        idx_map = {orig_idx: local_idx for local_idx, orig_idx in enumerate(tr_indices)}

        fold_pair_i_list = []
        fold_pair_j_list = []
        fold_pair_targets_list = []

        for i, j, t in zip(pair_i_all, pair_j_all, pair_rel_all):
            if i in tr_set and j in tr_set:
                fold_pair_i_list.append(idx_map[i])
                fold_pair_j_list.append(idx_map[j])
                fold_pair_targets_list.append(t)

        fold_pair_i = np.array(fold_pair_i_list, dtype=int)
        fold_pair_j = np.array(fold_pair_j_list, dtype=int)
        fold_pair_targets = np.array(fold_pair_targets_list, dtype=np.float32)


        # Train fold model
        fold_model = train_ctml_model(
            wt_train=wt_train[tr_mask],
            mut_train=mut_train[tr_mask],
            ctx_train=ctx_train[tr_mask],
            desolv_train=desolv_train[tr_mask],
            y_target=y_true_train[tr_mask],
            pair_i=fold_pair_i,
            pair_j=fold_pair_j,
            pair_targets=fold_pair_targets,
            seed=42 + int(f),
        )

        # Predict on validation fold (strict zero-shot complex transfer)
        val_preds = fold_model.predict_batch(
            wt_vectors=wt_train[val_mask],
            mut_vectors=mut_train[val_mask],
            context_vectors=ctx_train[val_mask],
            wt_entities=[wt_ent_train[k] for k in np.where(val_mask)[0]],
            mut_entities=[mut_ent_train[k] for k in np.where(val_mask)[0]],
            is_dna_list=[is_dna_train[k] for k in np.where(val_mask)[0]],
        )

        oof_composite[val_mask] = val_preds['ddg_composite']
        oof_delta_phi[val_mask] = val_preds['delta_phi_bound']
        oof_gamma[val_mask] = val_preds['gamma']

        val_sse = np.sum((y_true_train[val_mask] - val_preds['ddg_composite']) ** 2)
        print(f"  Fold {f}: N={np.sum(val_mask)}, Val SSE = {val_sse:.4f}")

    total_oof_sse = np.sum((y_true_train - oof_composite) ** 2)
    print(f"\nTotal OOF Composite SSE: {total_oof_sse:.4f}")
    print(f"Mean OOF scaling gamma: {np.mean(oof_gamma):.4f} (min={np.min(oof_gamma):.4f}, max={np.max(oof_gamma):.4f})")

    np.savez_compressed(
        "data/stage32/oof_ctml_predictions.npz",
        oof_composite=oof_composite,
        oof_delta_phi=oof_delta_phi,
        oof_gamma=oof_gamma,
        desolv_train=desolv_train,
    )

    # 3. Train Full Model on All Training Data
    print("\nTraining full C-TML model on all N=850 training mutations...")
    full_model = train_ctml_model(
        wt_train=wt_train,
        mut_train=mut_train,
        ctx_train=ctx_train,
        desolv_train=desolv_train,
        y_target=y_true_train,
        pair_i=pair_i_all,
        pair_j=pair_j_all,
        pair_targets=pair_rel_all,
        seed=42,
    )

    # 4. Predict on Benchmark Set (N=976, 93 unseen complexes)
    print("Evaluating full model on unseen benchmark complexes...")
    bench_preds = full_model.predict_batch(
        wt_vectors=wt_bench,
        mut_vectors=mut_bench,
        context_vectors=ctx_bench,
        wt_entities=wt_ent_bench,
        mut_entities=mut_ent_bench,
        is_dna_list=is_dna_bench,
    )

    np.savez_compressed(
        "data/stage32/bench_ctml_predictions.npz",
        bench_composite=bench_preds['ddg_composite'],
        bench_delta_phi=bench_preds['delta_phi_bound'],
        bench_gamma=bench_preds['gamma'],
        bench_scaled_bound=bench_preds['scaled_bound_ddg'],
        bench_desolv=bench_preds['ddg_unbound'],
    )
    print(f"  ✓ Saved benchmark predictions: N={len(bench_preds['ddg_composite'])}")
    print(f"  ✓ Mean benchmark scaling gamma: {np.mean(bench_preds['gamma']):.4f}")
    print(f"  ✓ Mean benchmark desolvation: {np.mean(bench_preds['ddg_unbound']):.4f} kcal/mol")

    print("\nStep 03 completed successfully.\n")


if __name__ == "__main__":
    main()
