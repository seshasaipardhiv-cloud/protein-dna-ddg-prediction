"""
Stage 27 - Step 03: Discover Latent Regimes & Fit Prototypes
===========================================================
Selects the number of regimes K in {3, 4, 5, 6} using training OOF clustering evidence.
Fits LatentRegimeManager on training complex embeddings:
  - Learns K regime prototype vectors mu_1, ..., mu_K
  - Calibrates temperature tau and OOD scale sigma_ood
  - Evaluates soft regime posteriors p(k | C_j) for train (232) and bench (93)
  - Computes OOD shrinkage factors s_OOD(C_j)
Saves to data/stage27/regime_data.npz and results/stage27/stage27_regime_assignments.csv.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.regime_discovery import LatentRegimeManager

def discover_regimes():
    print("=" * 80)
    print("STAGE 27 - STEP 03: DISCOVER LATENT REGIMES & PROTOTYPES")
    print("=" * 80)

    # 1. Load complex embeddings
    cpx_data = np.load("data/stage27/complex_embeddings.npz")
    H_train = cpx_data['H_train']
    H_bench = cpx_data['H_bench']
    tr_cpx_list = cpx_data['train_cpx_list']
    bn_cpx_list = cpx_data['bench_cpx_list']

    # 2. Select K in {3, 4, 5, 6} strictly using training data evidence
    candidate_K = [3, 4, 5, 6]
    k_scores = {}
    print("Evaluating regime candidates K on training complex manifold:")
    for k in candidate_K:
        mgr = LatentRegimeManager(n_regimes=k, seed=42)
        mgr.fit(H_train)
        labels = np.argmax(mgr.compute_regime_posteriors(H_train), axis=1)
        if len(np.unique(labels)) > 1:
            sil = float(silhouette_score(H_train, labels))
        else:
            sil = -1.0
        k_scores[k] = sil
        print(f"  K = {k} : Silhouette Score = {sil:.4f}, Tau = {mgr.tau:.4f}, Sigma_OOD = {mgr.sigma_ood:.4f}")

    # Best K by training silhouette score
    best_K = max(k_scores.keys(), key=lambda k: k_scores[k])
    print(f"\nSelected optimal regime count strictly from training evidence: K* = {best_K}")

    # 3. Fit final regime manager on full training set
    final_mgr = LatentRegimeManager(n_regimes=best_K, seed=42)
    final_mgr.fit(H_train)

    # 4. Compute posteriors and OOD factors
    post_train = final_mgr.compute_regime_posteriors(H_train)
    post_bench = final_mgr.compute_regime_posteriors(H_bench)

    d_ood_tr, s_ood_tr = final_mgr.compute_ood_scores(H_train)
    d_ood_bn, s_ood_bn = final_mgr.compute_ood_scores(H_bench)

    out_file = "data/stage27/regime_data.npz"
    np.savez_compressed(
        out_file,
        prototypes=final_mgr.prototypes,
        tau=final_mgr.tau,
        sigma_ood=final_mgr.sigma_ood,
        best_K=best_K,
        post_train=post_train,
        post_bench=post_bench,
        d_ood_tr=d_ood_tr,
        s_ood_tr=s_ood_tr,
        d_ood_bn=d_ood_bn,
        s_ood_bn=s_ood_bn,
        tr_cpx_list=tr_cpx_list,
        bn_cpx_list=bn_cpx_list
    )

    # Export CSV for inspection
    df_reg = pd.DataFrame({
        "pdb_id": bn_cpx_list,
        "dominant_regime": np.argmax(post_bench, axis=1),
        "d_ood": d_ood_bn,
        "s_ood_shrinkage": s_ood_bn
    })
    for k in range(best_K):
        df_reg[f"p_regime_{k}"] = post_bench[:, k]

    os.makedirs("results/stage27", exist_ok=True)
    df_reg.to_csv("results/stage27/stage27_regime_assignments.csv", index=False)

    print(f"Saved regime data to {out_file}:")
    print(f"  Prototypes shape   : {final_mgr.prototypes.shape}")
    print(f"  Benchmark Mean s_OOD: {np.mean(s_ood_bn):.4f} (Median: {np.median(s_ood_bn):.4f})")
    print("Step 03 complete.")
    print("=" * 80)

if __name__ == '__main__':
    discover_regimes()
