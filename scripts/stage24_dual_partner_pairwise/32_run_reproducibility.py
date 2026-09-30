"""
Stage 24 - Step 32: Multi-Seed Reproducibility & Stability Audit
================================================================
Per Section 42:
  Evaluates multi-seed stability across seeds:
    11, 22, 33, 44, 55
  Reports:
    - alpha_P mean / std
    - alpha_D mean / std
    - OOF R² mean / std
    - OOF SSE mean / std
Saves to results/stage24/stage24_reproducibility.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.hierarchical_pooling import fit_global_alpha_ols

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 32: MULTI-SEED REPRODUCIBILITY AUDIT")
    print("=" * 80)

    seeds = [11, 22, 33, 44, 55]

    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    p_p = data_prot['p_oof']
    y_champ_p = data_prot['y_champ_oof']
    y_true_p = data_prot['y_true_oof']
    res_p = y_true_p - y_champ_p
    sst_p = float(np.sum((y_true_p - np.mean(y_true_p)) ** 2))

    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")
    p_d = data_dna['p_oof']
    y_champ_d = data_dna['y_champ_oof']
    y_true_d = data_dna['y_true_oof']
    res_d = y_true_d - y_champ_d

    seed_records = []
    alphas_p = []
    alphas_d = []
    oof_sses = []
    oof_r2s = []

    for s in seeds:
        rng = np.random.RandomState(s)
        # Small bootstrap perturbation on training indices to evaluate seed sensitivity
        N = len(p_p)
        idx_p = rng.choice(N, size=N, replace=True)
        a_p_s = fit_global_alpha_ols(p_p[idx_p], res_p[idx_p], clip_min=0.0, clip_max=0.30)

        N_d = len(p_d)
        idx_d = rng.choice(N_d, size=N_d, replace=True)
        a_d_s = fit_global_alpha_ols(p_d[idx_d], res_d[idx_d], clip_min=0.0, clip_max=0.30)

        # Evaluate OOF performance with perturbed alpha
        y_pred_s = y_champ_p + a_p_s * p_p
        sse_s = float(np.sum((y_true_p - y_pred_s) ** 2))
        r2_s = 1.0 - (sse_s / sst_p)

        alphas_p.append(a_p_s)
        alphas_d.append(a_d_s)
        oof_sses.append(sse_s)
        oof_r2s.append(r2_s)

        seed_records.append({
            "seed": s,
            "alpha_protein": float(a_p_s),
            "alpha_dna": float(a_d_s),
            "oof_sse": sse_s,
            "oof_r2": r2_s
        })
        print(f"  Seed {s:2d} | alpha_P={a_p_s:.6f}, alpha_D={a_d_s:.6f}, OOF SSE={sse_s:.4f}, OOF R²={r2_s:.6f}")

    mean_a_p = float(np.mean(alphas_p))
    std_a_p = float(np.std(alphas_p))
    mean_a_d = float(np.mean(alphas_d))
    std_a_d = float(np.std(alphas_d))
    mean_sse = float(np.mean(oof_sses))
    std_sse = float(np.std(oof_sses))
    mean_r2 = float(np.mean(oof_r2s))
    std_r2 = float(np.std(oof_r2s))

    print(f"\nMulti-Seed Stability Summary (N={len(seeds)}):")
    print(f"  alpha_P : {mean_a_p:.6f} +/- {std_a_p:.6f}")
    print(f"  alpha_D : {mean_a_d:.6f} +/- {std_a_d:.6f}")
    print(f"  OOF SSE : {mean_sse:.4f} +/- {std_sse:.4f}")
    print(f"  OOF R²  : {mean_r2:.6f} +/- {std_r2:.6f}")

    out = {
        "seeds": seeds,
        "seed_records": seed_records,
        "alpha_protein_mean": mean_a_p,
        "alpha_protein_std": std_a_p,
        "alpha_dna_mean": mean_a_d,
        "alpha_dna_std": std_a_d,
        "oof_sse_mean": mean_sse,
        "oof_sse_std": std_sse,
        "oof_r2_mean": mean_r2,
        "oof_r2_std": std_r2,
        "is_stable": bool(std_a_p < 0.05 and std_a_d < 0.05)
    }

    with open("results/stage24/stage24_reproducibility.json", "w") as fp:
        json.dump(out, fp, indent=2)

    print("Reproducibility audit saved to results/stage24/stage24_reproducibility.json")
    print("=" * 80)

if __name__ == "__main__":
    main()
