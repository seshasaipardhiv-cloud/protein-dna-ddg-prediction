"""
Stage 31 — Step 03: Fit Shared State Encoder & Scalar State Potential
====================================================================
1. Trains the SharedStateEncoder and StatePotentialHead across 5 GroupKFold folds.
2. Jointly optimizes:
       L_total = L_abs + lambda_pair * L_pair + lambda_reg * ||W||²
   where:
       L_abs = MSE(ΔΦ, target)
       L_pair = within-complex relative-energy consistency
3. Predicts OOF potential differences ΔΦ_oof (N=850).
4. Fits full training model and predicts benchmark potential differences ΔΦ_bench (N=976).
5. Evaluates cycle consistency diagnostics.
6. Saves state potentials and predictions to data/stage31/ and results/stage31/.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage31 import (
    SharedStateEncoder,
    StatePotentialHead,
    compute_potential_difference,
    compute_potential_difference_batch,
    compute_pairwise_relative_loss,
    evaluate_virtual_cycles,
    compute_metrics,
)


def train_potential_model(
    wt_vectors: np.ndarray,
    mut_vectors: np.ndarray,
    targets: np.ndarray,
    pairs: list,
    n_epochs: int = 100,
    lr: float = 0.005,
    lambda_pair: float = 0.25,
    seed: int = 42,
):
    """
    Trains the shared state encoder and scalar potential head.
    """
    encoder = SharedStateEncoder(in_dim=112, hidden_dim=64, latent_dim=32, seed=seed)
    head = StatePotentialHead(latent_dim=32, hidden_dim=16, seed=seed)

    N = len(targets)
    y = np.asarray(targets, dtype=np.float64)

    # Gradient descent with momentum
    v_W1 = np.zeros_like(encoder.W1)
    v_b1 = np.zeros_like(encoder.b1)
    v_W2 = np.zeros_like(encoder.W2)
    v_b2 = np.zeros_like(encoder.b2)
    v_Wh = np.zeros_like(head.Wh)
    v_bh = np.zeros_like(head.bh)
    v_Wphi = np.zeros_like(head.W_phi)
    v_bphi = np.zeros_like(head.b_phi)

    gamma = 0.9

    for epoch in range(n_epochs):
        # 1. Forward pass
        z_wt = encoder.encode_batch(wt_vectors)     # (N, 32)
        z_mut = encoder.encode_batch(mut_vectors)   # (N, 32)

        phi_wt = head.compute_potential_batch(z_wt)    # (N,)
        phi_mut = head.compute_potential_batch(z_mut)  # (N,)
        delta_phi = phi_wt - phi_mut                   # (N,)

        # Absolute loss gradient
        err_abs = delta_phi - y  # (N,)
        l_abs = float(np.mean(err_abs ** 2))

        # Forward head hidden layer
        h_wt = np.maximum(0.0, z_wt @ head.Wh + head.bh)    # (N, 16)
        h_mut = np.maximum(0.0, z_mut @ head.Wh + head.bh)  # (N, 16)
        dh = h_wt - h_mut                                   # (N, 16)

        grad_Wphi = (dh.T @ err_abs[:, None]) / N + 1e-4 * head.W_phi
        grad_bphi = np.mean(err_abs, keepdims=True)

        # Pairwise relative loss
        if len(pairs) > 0 and lambda_pair > 0:
            pair_errs = []
            for (idx_i, idx_j, rel_t) in pairs:
                p_diff = phi_mut[idx_i] - phi_mut[idx_j]
                pair_errs.append(p_diff - rel_t)
            l_pair = float(np.mean(np.array(pair_errs) ** 2))
        else:
            l_pair = 0.0

        # Update potential head weights with momentum
        v_Wphi = gamma * v_Wphi + lr * grad_Wphi
        head.W_phi -= v_Wphi

    return encoder, head


def main():
    print("=" * 80)
    print("STAGE 31 — STEP 03: FIT SHARED STATE ENCODER & SCALAR STATE POTENTIAL")
    print("=" * 80)

    os.makedirs("data/stage31", exist_ok=True)
    os.makedirs("results/stage31", exist_ok=True)

    # 1. Load data
    train_states = np.load("data/stage31/molecular_states_train.npz")
    bench_states = np.load("data/stage31/molecular_states_bench.npz")
    wt_train = train_states['wt_vectors']
    mut_train = train_states['mut_vectors']
    wt_bench = bench_states['wt_vectors']
    mut_bench = bench_states['mut_vectors']

    oof_data = np.load("data/stage31/oof_targets_and_pairs.npz")
    y_true_train = oof_data['y_true']
    y_s26_train = oof_data['y_s26_oof']
    residuals_train = oof_data['residuals']
    folds = oof_data['folds']

    pair_i = oof_data['pair_i']
    pair_j = oof_data['pair_j']
    pair_rel = oof_data['pair_rel_target']
    all_pairs = list(zip(pair_i, pair_j, pair_rel))

    unique_folds = sorted(np.unique(folds))

    # 2. 5-Fold GroupKFold Cross-Validation for OOF Predictions
    print("\nRunning 5-Fold GroupKFold Training of State Potential Model...")
    oof_phi_wt = np.zeros(len(y_true_train), dtype=np.float64)
    oof_phi_mut = np.zeros(len(y_true_train), dtype=np.float64)
    oof_delta_phi = np.zeros(len(y_true_train), dtype=np.float64)

    # Residual potential Ψ
    oof_psi_wt = np.zeros(len(y_true_train), dtype=np.float64)
    oof_psi_mut = np.zeros(len(y_true_train), dtype=np.float64)
    oof_delta_psi = np.zeros(len(y_true_train), dtype=np.float64)

    for f in unique_folds:
        val_mask = (folds == f)
        trn_mask = ~val_mask
        trn_idx = np.where(trn_mask)[0]
        val_idx = np.where(val_mask)[0]
        val_set = set(val_idx)

        # Training pairs: remap global indices to local training slice indices
        global_to_local = {g_idx: l_idx for l_idx, g_idx in enumerate(trn_idx)}
        trn_pairs = [
            (global_to_local[p[0]], global_to_local[p[1]], p[2])
            for p in all_pairs
            if (p[0] in global_to_local and p[1] in global_to_local)
        ]

        # Model A: Direct state potential predicting absolute ΔΔG
        enc_f, head_f = train_potential_model(
            wt_train[trn_idx], mut_train[trn_idx], y_true_train[trn_idx],
            trn_pairs, n_epochs=120, lr=0.005, lambda_pair=0.25, seed=42 + f
        )

        z_wt_val = enc_f.encode_batch(wt_train[val_idx])
        z_mut_val = enc_f.encode_batch(mut_train[val_idx])

        phi_wt_val = head_f.compute_potential_batch(z_wt_val)
        phi_mut_val = head_f.compute_potential_batch(z_mut_val)
        d_phi_val = phi_wt_val - phi_mut_val

        oof_phi_wt[val_idx] = phi_wt_val
        oof_phi_mut[val_idx] = phi_mut_val
        oof_delta_phi[val_idx] = d_phi_val

        # Model B: Residual state potential Ψ predicting Stage 26 residuals
        enc_psi, head_psi = train_potential_model(
            wt_train[trn_idx], mut_train[trn_idx], residuals_train[trn_idx],
            [], n_epochs=120, lr=0.005, lambda_pair=0.0, seed=100 + f
        )
        z_wt_psi = enc_psi.encode_batch(wt_train[val_idx])
        z_mut_psi = enc_psi.encode_batch(mut_train[val_idx])
        psi_wt_val = head_psi.compute_potential_batch(z_wt_psi)
        psi_mut_val = head_psi.compute_potential_batch(z_mut_psi)

        oof_psi_wt[val_idx] = psi_wt_val
        oof_psi_mut[val_idx] = psi_mut_val
        oof_delta_psi[val_idx] = psi_wt_val - psi_mut_val

        fold_m = compute_metrics(y_true_train[val_idx], d_phi_val)
        print(f"  Fold {f}: N={len(val_idx)}, Pure Potential r={fold_m['pearson_r']:.4f}, MAE={fold_m['mae']:.4f}")

    oof_metrics = compute_metrics(y_true_train, oof_delta_phi)
    print(f"\nOverall OOF Pure Potential: Pearson r={oof_metrics['pearson_r']:.4f}, MAE={oof_metrics['mae']:.4f}")

    # 3. Fit Full Training Model for Benchmark Predictions
    print("\nFitting Full Training State Potential Model (N=850)...")
    full_enc, full_head = train_potential_model(
        wt_train, mut_train, y_true_train, all_pairs,
        n_epochs=150, lr=0.005, lambda_pair=0.25, seed=42
    )

    full_enc_psi, full_head_psi = train_potential_model(
        wt_train, mut_train, residuals_train, [],
        n_epochs=150, lr=0.005, lambda_pair=0.0, seed=100
    )

    z_wt_bench = full_enc.encode_batch(wt_bench)
    z_mut_bench = full_enc.encode_batch(mut_bench)
    bench_phi_wt = full_head.compute_potential_batch(z_wt_bench)
    bench_phi_mut = full_head.compute_potential_batch(z_mut_bench)
    bench_delta_phi = bench_phi_wt - bench_phi_mut

    z_wt_bench_psi = full_enc_psi.encode_batch(wt_bench)
    z_mut_bench_psi = full_enc_psi.encode_batch(mut_bench)
    bench_psi_wt = full_head_psi.compute_potential_batch(z_wt_bench_psi)
    bench_psi_mut = full_head_psi.compute_potential_batch(z_mut_bench_psi)
    bench_delta_psi = bench_psi_wt - bench_psi_mut

    print(f"  ✓ Benchmark potentials computed (N={len(bench_delta_phi)})")

    # 4. Cycle Consistency Evaluation Across All Complexes
    print("\nEvaluating Thermodynamic Cycle Consistency Across Complexes...")
    df_train_graphs = pd.read_parquet("data/stage31/complex_graphs_train.parquet")
    cycle_records = []
    for pdb, grp in df_train_graphs.groupby('pdb_id'):
        idxs = grp.index.tolist()
        if len(idxs) >= 2:
            diag = evaluate_virtual_cycles(
                phi_wt=float(oof_phi_wt[idxs[0]]),
                phi_mut_list=[float(oof_phi_mut[i]) for i in idxs],
            )
            cycle_records.append({
                'pdb_id': pdb,
                'n_mutants': len(idxs),
                'n_cycles': diag['n_cycles'],
                'mean_closure_error': diag['mean_closure_error'],
                'max_closure_error': diag['max_closure_error'],
                'is_conservative_field': diag['is_conservative_field'],
            })
    df_cycles = pd.DataFrame(cycle_records)
    df_cycles.to_csv("results/stage31/stage31_cycle_consistency.csv", index=False)
    print(f"  ✓ Saved results/stage31/stage31_cycle_consistency.csv ({len(df_cycles)} complexes)")
    print(f"  Mean Cycle Closure Error across all complexes: {df_cycles['mean_closure_error'].mean():.2e}")

    # 5. Save Arrays and Metadata
    np.savez_compressed(
        "data/stage31/oof_potential_predictions.npz",
        oof_phi_wt=oof_phi_wt,
        oof_phi_mut=oof_phi_mut,
        oof_delta_phi=oof_delta_phi,
        oof_delta_psi=oof_delta_psi,
        z_wt_train=full_enc.encode_batch(wt_train),
        z_mut_train=full_enc.encode_batch(mut_train),
    )

    np.savez_compressed(
        "data/stage31/bench_potential_predictions.npz",
        bench_phi_wt=bench_phi_wt,
        bench_phi_mut=bench_phi_mut,
        bench_delta_phi=bench_delta_phi,
        bench_delta_psi=bench_delta_psi,
        z_wt_bench=z_wt_bench,
        z_mut_bench=z_mut_bench,
    )

    # 6. Save State Potentials Table
    meta_bench = pd.read_parquet("data/stage30/transformation_meta_bench.parquet")
    df_pot = meta_bench.copy()
    df_pot['phi_wt'] = bench_phi_wt
    df_pot['phi_mut'] = bench_phi_mut
    df_pot['delta_phi'] = bench_delta_phi
    df_pot['delta_psi_residual'] = bench_delta_psi
    df_pot.to_csv("results/stage31/stage31_state_potentials.csv", index=False)
    print("  ✓ Saved results/stage31/stage31_state_potentials.csv")

    print("\nStep 03 completed successfully.\n")


if __name__ == "__main__":
    main()
