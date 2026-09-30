"""
Stage 24 - Step 08: Generate Protein Pairwise Signal
====================================================
Generates out-of-fold and benchmark pairwise scalar scores z_P and
champion-referenced pairwise correction signals p_P = z_P - y_champ:
  - OOF evaluated fold-by-fold using held-out fold models
  - Benchmark evaluated via fold-ensemble average
Saves to data/stage24/protein_pairwise_signal.npz.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.pairwise_architectures import ProteinPairwiseEncoder

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 08: GENERATE PROTEIN PAIRWISE SIGNAL")
    print("=" * 80)

    # 1. Load protein training data
    data_tr = np.load("data/stage24/pairwise_protein_train.npz")
    X_tr = data_tr['X_train']
    y_tr = data_tr['y_train']
    sample_folds = data_tr['sample_folds']
    N_tr = len(X_tr)

    # Load champion OOF predictions for protein training samples
    data_champ_oof = np.load("data/stage21/champion_oof_residuals.npz")
    y_champ_tr = data_champ_oof['y_champ_oof']
    assert len(y_champ_tr) == N_tr

    # 2. Compute OOF z_P
    z_oof = np.zeros(N_tr, dtype=np.float32)

    for f in range(5):
        val_mask = (sample_folds == f)
        model = ProteinPairwiseEncoder(in_dim=78, hidden_dim=64)
        model.load_state_dict(torch.load(f"data/stage24/protein_encoder_fold{f}.pt"))
        model.eval()

        with torch.no_grad():
            x_val = torch.tensor(X_tr[val_mask], dtype=torch.float32)
            _, z_val, _ = model.encode(x_val)
            z_oof[val_mask] = z_val.squeeze(-1).cpu().numpy()

    p_oof = z_oof - y_champ_tr
    residual_oof = y_tr - y_champ_tr

    print(f"Protein OOF Signal Generated (N={N_tr}):")
    print(f"  z_oof mean: {np.mean(z_oof):.4f}, std: {np.std(z_oof):.4f}")
    print(f"  p_oof mean: {np.mean(p_oof):.4f}, std: {np.std(p_oof):.4f}")
    print(f"  Corr(p_oof, residual_oof): {np.corrcoef(p_oof, residual_oof)[0, 1]:.4f}")

    # 3. Compute Benchmark z_P
    X_bench = np.load("data/stage21/mutation_state_bench.npz")['X']
    data_champ_bm = np.load("data/stage21/benchmark_champion.npz")
    y_champ_bm = data_champ_bm['y_champ']
    N_bm = len(X_bench)
    assert len(y_champ_bm) == N_bm

    z_bm_folds = np.zeros((5, N_bm), dtype=np.float32)
    with torch.no_grad():
        x_bench_t = torch.tensor(X_bench, dtype=torch.float32)
        for f in range(5):
            model = ProteinPairwiseEncoder(in_dim=78, hidden_dim=64)
            model.load_state_dict(torch.load(f"data/stage24/protein_encoder_fold{f}.pt"))
            model.eval()
            _, z_f, _ = model.encode(x_bench_t)
            z_bm_folds[f] = z_f.squeeze(-1).cpu().numpy()

    z_bm = np.mean(z_bm_folds, axis=0)
    p_bm = z_bm - y_champ_bm

    print(f"Protein Benchmark Signal Generated (N={N_bm}):")
    print(f"  z_bm mean: {np.mean(z_bm):.4f}, std: {np.std(z_bm):.4f}")
    print(f"  p_bm mean: {np.mean(p_bm):.4f}, std: {np.std(p_bm):.4f}")

    np.savez_compressed(
        "data/stage24/protein_pairwise_signal.npz",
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
        "partner": "protein",
        "n_oof": N_tr,
        "n_bench": N_bm,
        "corr_p_residual_oof": float(np.corrcoef(p_oof, residual_oof)[0, 1]),
        "p_oof_std": float(np.std(p_oof)),
        "p_bm_std": float(np.std(p_bm))
    }

    with open("results/stage24/stage24_protein_signal_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Protein pairwise signal successfully generated and stored.")
    print("=" * 80)

if __name__ == "__main__":
    main()
