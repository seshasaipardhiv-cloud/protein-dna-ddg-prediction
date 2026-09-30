"""
Stage 24 - Step 09: Generate DNA Pairwise Signal
================================================
Generates out-of-fold and benchmark pairwise scalar scores z_D and
pairwise correction signals p_D for DNA mutations:
  - OOF evaluated fold-by-fold using held-out DNA encoder models
  - Benchmark evaluated via fold-ensemble average
Saves to data/stage24/dna_pairwise_signal.npz.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.pairwise_architectures import DNAPairwiseEncoder

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 09: GENERATE DNA PAIRWISE SIGNAL")
    print("=" * 80)

    # 1. Load DNA training data
    data_tr = np.load("data/stage24/pairwise_dna_train.npz")
    X_tr = data_tr['X_train']
    y_tr = data_tr['y_train']
    sample_folds = data_tr['folds']
    # If sample_folds was not saved, load from original dataset
    if 'sample_folds' in data_tr:
        sample_folds = data_tr['sample_folds']
    else:
        sample_folds = np.load("data/stage24/pairwise_dna_train.npz")['folds']

    N_tr = len(X_tr)

    # Compute baseline reference on DNA (foldwise mean)
    y_champ_tr = np.zeros(N_tr, dtype=np.float32)
    for f in range(5):
        val_mask = (sample_folds == f)
        train_mask = ~val_mask
        y_champ_tr[val_mask] = float(np.mean(y_tr[train_mask])) if np.sum(train_mask) > 0 else float(np.mean(y_tr))

    # 2. Compute OOF z_D
    z_oof = np.zeros(N_tr, dtype=np.float32)

    for f in range(5):
        val_mask = (sample_folds == f)
        model = DNAPairwiseEncoder(in_dim=78, hidden_dim=64)
        model.load_state_dict(torch.load(f"data/stage24/dna_encoder_fold{f}.pt"))
        model.eval()

        with torch.no_grad():
            x_val = torch.tensor(X_tr[val_mask], dtype=torch.float32)
            _, z_val, _ = model.encode(x_val)
            z_oof[val_mask] = z_val.squeeze(-1).cpu().numpy()

    p_oof = z_oof - y_champ_tr
    residual_oof = y_tr - y_champ_tr

    print(f"DNA OOF Signal Generated (N={N_tr}):")
    print(f"  z_oof mean: {np.mean(z_oof):.4f}, std: {np.std(z_oof):.4f}")
    print(f"  p_oof mean: {np.mean(p_oof):.4f}, std: {np.std(p_oof):.4f}")
    corr_dna = float(np.corrcoef(p_oof, residual_oof)[0, 1]) if np.std(p_oof) > 1e-6 and np.std(residual_oof) > 1e-6 else 0.0
    print(f"  Corr(p_oof, residual_oof): {corr_dna:.4f}")

    # 3. Compute Benchmark z_D (evaluating DNA encoder on benchmark mutations)
    X_bench = np.load("data/stage21/mutation_state_bench.npz")['X']
    data_champ_bm = np.load("data/stage21/benchmark_champion.npz")
    y_champ_bm = data_champ_bm['y_champ']
    N_bm = len(X_bench)

    z_bm_folds = np.zeros((5, N_bm), dtype=np.float32)
    with torch.no_grad():
        x_bench_t = torch.tensor(X_bench, dtype=torch.float32)
        for f in range(5):
            model = DNAPairwiseEncoder(in_dim=78, hidden_dim=64)
            model.load_state_dict(torch.load(f"data/stage24/dna_encoder_fold{f}.pt"))
            model.eval()
            _, z_f, _ = model.encode(x_bench_t)
            z_bm_folds[f] = z_f.squeeze(-1).cpu().numpy()

    z_bm = np.mean(z_bm_folds, axis=0)
    p_bm = z_bm - y_champ_bm

    print(f"DNA Benchmark Signal Generated (N={N_bm}):")
    print(f"  z_bm mean: {np.mean(z_bm):.4f}, std: {np.std(z_bm):.4f}")
    print(f"  p_bm mean: {np.mean(p_bm):.4f}, std: {np.std(p_bm):.4f}")

    np.savez_compressed(
        "data/stage24/dna_pairwise_signal.npz",
        z_oof=z_oof,
        p_oof=p_oof,
        y_champ_oof=y_champ_tr,
        y_true_oof=y_tr,
        sample_folds_oof=sample_folds,
        z_bm=z_bm,
        p_bm=p_bm,
        y_champ_bm=y_champ_bm
    )

    summary = {
        "partner": "dna",
        "n_oof": N_tr,
        "n_bench": N_bm,
        "corr_p_residual_oof": corr_dna,
        "p_oof_std": float(np.std(p_oof)),
        "p_bm_std": float(np.std(p_bm))
    }

    with open("results/stage24/stage24_dna_signal_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("DNA pairwise signal successfully generated and stored.")
    print("=" * 80)

if __name__ == "__main__":
    main()
