"""
Stage 28 REF — Step 02: Train Recognition Field 5-Fold CV
==========================================================
Trains the Stage 28 Recognition Energy Field using 5-fold PDB GroupKFold.
Each fold:
    - Train on 4 folds (no leakage of benchmark PDBs)
    - Validate on held-out fold
    - Generate OOF predictions

Saves:
    models/stage28_ref/fold{k}_model.pt
    data/stage28_ref/oof_predictions.npz

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28 import (
    Stage28Model,
    Stage28FeatureBundle,
    Stage28FeatureScaler,
    train_single_fold,
    predict_from_bundle,
    compute_metrics,
)


def load_train_bundle(scaler=None):
    """Load and optionally scale training feature bundle."""
    data = np.load("data/stage28_ref/features_train.npz")
    bundle = Stage28FeatureBundle(
        phys_wt=data['phys_wt'],
        phys_mut=data['phys_mut'],
        delta_features=data['delta_features'],
        esm_features=data['esm_features'],
        geo_features=data['geo_features'],
        dna_base_wt=data['dna_base_wt'],
        dna_base_mut=data['dna_base_mut'],
        dna_shape_wt=data['dna_shape_wt'],
        dna_shape_mut=data['dna_shape_mut'],
        dna_ctx=data['dna_ctx'],
        y=data['y'],
    )
    fold_ids = data['fold']

    if scaler is not None:
        bundle = scaler.transform(bundle)

    return bundle, fold_ids


def train_recognition_field():
    print("=" * 80)
    print("STAGE 28 REF - STEP 02: TRAIN RECOGNITION FIELD (5-FOLD PDB GROUPKFOLD)")
    print("=" * 80)

    os.makedirs("models/stage28_ref", exist_ok=True)
    os.makedirs("data/stage28_ref", exist_ok=True)

    # Model hyperparameters
    PROT_LATENT = 32
    RANK = 16
    N_EPOCHS = 80
    LR = 3e-4
    BATCH_SIZE = 64
    DROPOUT = 0.1
    SEEDS = [11, 22, 33, 44, 55]  # multi-seed for reproducibility report

    # Load features
    print("\nLoading feature arrays...")
    data_tr = np.load("data/stage28_ref/features_train.npz")
    fold_ids = data_tr['fold']
    y_train = data_tr['y'].astype(np.float64)
    n_train = len(y_train)
    n_folds = 5

    print(f"  Training samples: {n_train}")
    print(f"  Folds: {n_folds} (PDB GroupKFold)")
    print(f"  Model: prot_latent={PROT_LATENT}, rank={RANK}")

    # OOF predictions accumulator
    oof_preds = np.zeros(n_train, dtype=np.float64)
    oof_delta_E = np.zeros(n_train, dtype=np.float64)
    oof_delta_base = np.zeros(n_train, dtype=np.float64)
    oof_delta_shape = np.zeros(n_train, dtype=np.float64)
    oof_delta_ctx = np.zeros(n_train, dtype=np.float64)
    oof_uncertainty = np.zeros(n_train, dtype=np.float64)

    fold_results = []

    for fold_k in range(n_folds):
        print(f"\n── Fold {fold_k} ──────────────────────────────────────────────────────")
        seed = SEEDS[fold_k]
        torch.manual_seed(seed)
        np.random.seed(seed)

        train_mask = (fold_ids != fold_k)
        val_mask = (fold_ids == fold_k)
        print(f"  Train: {train_mask.sum()}, Val: {val_mask.sum()}")

        # Slice feature bundles for this fold
        def slice_bundle(mask):
            return Stage28FeatureBundle(
                phys_wt=data_tr['phys_wt'][mask],
                phys_mut=data_tr['phys_mut'][mask],
                delta_features=data_tr['delta_features'][mask],
                esm_features=data_tr['esm_features'][mask],
                geo_features=data_tr['geo_features'][mask],
                dna_base_wt=data_tr['dna_base_wt'][mask],
                dna_base_mut=data_tr['dna_base_mut'][mask],
                dna_shape_wt=data_tr['dna_shape_wt'][mask],
                dna_shape_mut=data_tr['dna_shape_mut'][mask],
                dna_ctx=data_tr['dna_ctx'][mask],
                y=data_tr['y'][mask].astype(np.float64),
            )

        bundle_tr = slice_bundle(train_mask)
        bundle_val = slice_bundle(val_mask)

        # Fit scaler on train fold
        scaler = Stage28FeatureScaler()
        bundle_tr = scaler.fit_transform(bundle_tr)
        bundle_val = scaler.transform(bundle_val)

        # Initialize model
        model = Stage28Model(
            prot_latent=PROT_LATENT,
            dna_shape_latent=8,
            dna_ctx_latent=16,
            rank=RANK,
            dropout=DROPOUT,
        )

        # Train
        print(f"  Training for {N_EPOCHS} epochs...")
        model, history = train_single_fold(
            model, bundle_tr, bundle_val,
            n_epochs=N_EPOCHS, lr=LR, batch_size=BATCH_SIZE,
            uncertainty_weight=0.05, device='cpu', seed=seed,
        )

        # OOF predictions
        oof_out = predict_from_bundle(model, bundle_val)

        # Store OOF predictions (unscaling not needed since y scale unchanged)
        oof_preds[val_mask] = oof_out['ddg_hat']
        oof_delta_E[val_mask] = oof_out['delta_E']
        oof_delta_base[val_mask] = oof_out['delta_base']
        oof_delta_shape[val_mask] = oof_out['delta_shape']
        oof_delta_ctx[val_mask] = oof_out['delta_context']
        oof_uncertainty[val_mask] = oof_out['uncertainty']

        # Save model checkpoint
        ckpt_path = f"models/stage28_ref/fold{fold_k}_model.pt"
        torch.save(model.state_dict(), ckpt_path)

        # Save scaler
        import pickle
        with open(f"models/stage28_ref/fold{fold_k}_scaler.pkl", 'wb') as f:
            pickle.dump(scaler, f)

        # Evaluate OOF
        y_val = y_train[val_mask]
        m_val = compute_metrics(y_val, oof_out['ddg_hat'])
        fold_results.append({
            'fold': fold_k,
            'n_val': int(val_mask.sum()),
            'best_val_sse': history['best_val_sse'],
            'final_train_loss': history['train_loss'][-1],
            'val_r2': m_val['r2'],
            'val_sse': m_val['sse'],
            'val_r': m_val['r'],
            'val_mae': m_val['mae'],
        })

        print(f"  Fold {fold_k}: val R²={m_val['r2']:.4f}, val SSE={m_val['sse']:.2f}, "
              f"val MAE={m_val['mae']:.4f}, train_loss={history['train_loss'][-1]:.4f}")

    # OOF summary
    m_oof = compute_metrics(y_train, oof_preds)
    print(f"\n── OOF Summary ──────────────────────────────────────────────────────────")
    print(f"  R²  = {m_oof['r2']:.6f}")
    print(f"  SSE = {m_oof['sse']:.4f}")
    print(f"  r   = {m_oof['r']:.4f}")
    print(f"  MAE = {m_oof['mae']:.4f}")

    # Save OOF predictions
    np.savez_compressed(
        "data/stage28_ref/oof_predictions.npz",
        y_true=y_train,
        oof_preds=oof_preds,
        oof_delta_E=oof_delta_E,
        oof_delta_base=oof_delta_base,
        oof_delta_shape=oof_delta_shape,
        oof_delta_ctx=oof_delta_ctx,
        oof_uncertainty=oof_uncertainty,
        fold_ids=fold_ids,
    )
    print("\n  Saved: data/stage28_ref/oof_predictions.npz")

    # Save fold results
    with open("data/stage28_ref/fold_results.json", "w") as f:
        json.dump({
            'folds': fold_results,
            'oof_r2': m_oof['r2'],
            'oof_sse': m_oof['sse'],
            'oof_r': m_oof['r'],
            'oof_mae': m_oof['mae'],
            'oof_rmse': m_oof['rmse'],
        }, f, indent=2)
    print("  Saved: data/stage28_ref/fold_results.json")

    print("\nStep 02 complete.")
    print("=" * 80)


if __name__ == '__main__':
    train_recognition_field()
