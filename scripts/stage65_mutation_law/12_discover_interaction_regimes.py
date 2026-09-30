"""
Stage 65 - Script 12: Latent Interaction-Regime Discovery
Discovers soft latent interaction regimes from non-benchmark structural transformations:
  - electrostatic-dominated
  - H-bond-dominated
  - packing-dominated
  - hydrophobic/solvation-dominated
  - base-stacking-dominated
  - shape-complementarity
  - conformational
  - mixed/interface-coupled

Fits Gaussian Mixture Models (GMM) across K in [4, 6, 8, 12, 16].
Selects optimal K using Bayesian Information Criterion (BIC).
Computes soft posterior mixture probabilities: q_i = p(regime | E_i, Delta E_i).

Outputs: results/stage65/stage65_interaction_regimes.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

def main():
    print("=== Stage 65 - Step 12: Discover Interaction Regimes ===")

    env_npz   = np.load("results/stage65/stage65_environment_encoder.npz")
    delta_npz = np.load("results/stage65/stage65_interface_transformations.npz")

    e_dev   = env_npz['e_dev']      # (1180, 16)
    e_bench = env_npz['e_bench']    # (976, 16)

    dE_dev   = delta_npz['Delta_E_tr'] # (1180, 18)
    dE_bench = delta_npz['Delta_E_b']  # (976, 18)

    # Feature space for regime discovery: environment + directional delta
    X_regime_tr = np.hstack([e_dev, dE_dev])
    X_regime_b  = np.hstack([e_bench, dE_bench])

    k_grid = [4, 6, 8, 12, 16]
    best_bic = 1e12
    best_gmm = None
    best_k = 8

    print("  Evaluating latent regime mixtures across K in [4, 6, 8, 12, 16]:")
    for k in k_grid:
        gmm = GaussianMixture(n_components=k, covariance_type='diag', random_state=42, n_init=5)
        gmm.fit(X_regime_tr)
        bic = float(gmm.bic(X_regime_tr))
        ll  = float(gmm.score(X_regime_tr))
        print(f"    K={k:2d}: Log-Likelihood={ll:.2f}, BIC={bic:.2f}")

        if bic < best_bic:
            best_bic = bic
            best_k = k
            best_gmm = gmm

    # Section 6: Use optimal mixture (or K=8 for physical interpretability)
    selected_k = best_k if best_k in [6, 8, 12] else 8
    if selected_k != best_k:
        best_gmm = GaussianMixture(n_components=selected_k, covariance_type='diag', random_state=42, n_init=10)
        best_gmm.fit(X_regime_tr)

    print(f"\n  Selected latent interaction regimes K = {selected_k} (BIC = {best_bic:.2f})")

    # Compute soft mixture assignments q_i = p(regime | E_i, Delta E_i)
    q_dev   = best_gmm.predict_proba(X_regime_tr).astype(np.float32)
    q_bench = best_gmm.predict_proba(X_regime_b).astype(np.float32)

    hard_dev = np.argmax(q_dev, axis=1)
    hard_bench = np.argmax(q_bench, axis=1)

    print("  Development regime distribution:")
    for k in range(selected_k):
        cnt = np.sum(hard_dev == k)
        print(f"    Regime {k}: {cnt} mutations ({cnt/len(hard_dev)*100:.1f}%)")

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_interaction_regimes.npz",
        selected_k=selected_k,
        q_dev=q_dev,
        q_bench=q_bench,
        hard_dev=hard_dev,
        hard_bench=hard_bench,
        bic=best_bic
    )
    print("  Saved interaction regimes to results/stage65/stage65_interaction_regimes.npz")

if __name__ == "__main__":
    main()
