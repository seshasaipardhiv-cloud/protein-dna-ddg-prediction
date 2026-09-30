"""
Stage 54 - Step 09: Uncertainty Estimation & Disagreement Modeling
Estimates conservative residual uncertainty sigma_mu(x) from:
  1. Operator hierarchical standard error sigma_op(x)
  2. Contextual model dispersion sigma_ctx(x)
  3. Disagreement between operator and contextual models: |mu_op(x) - mu_ctx(x)|
  4. Operator sample sparsity penalty: 1 / sqrt(n_support + 1)
Produces results/stage54/stage54_uncertainty_model.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR


def run_uncertainty_model():
    print("=" * 80)
    print("STAGE 54 - STEP 09: UNCERTAINTY ESTIMATION & DISAGREEMENT MODELING")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    op_data = np.load(STAGE54_RESULTS_DIR / "stage54_operator_prior.npz", allow_pickle=True)
    mu_op = op_data["mu_operator"]
    sigma_op = op_data["sigma_operator"]
    support = op_data["sample_support"]

    ctx_data = np.load(STAGE54_RESULTS_DIR / "stage54_contextual_model.npz", allow_pickle=True)
    mu_ctx = ctx_data["mu_context"]
    sigma_ctx = ctx_data["sigma_context"]

    # Disagreement between operator and context
    disagreement = np.abs(mu_op - mu_ctx)

    # Support sparsity penalty
    sparsity_penalty = 1.0 / np.sqrt(support + 1.0)

    # Total conservative uncertainty
    # sigma_total = sqrt(sigma_op^2 + sigma_ctx^2 + disagreement^2)
    sigma_total = np.sqrt(sigma_op**2 + sigma_ctx**2 + disagreement**2) + 0.1 * sparsity_penalty

    out_npz = STAGE54_RESULTS_DIR / "stage54_uncertainty_model.npz"
    np.savez_compressed(
        out_npz,
        disagreement=disagreement,
        sigma_operator=sigma_op,
        sigma_context=sigma_ctx,
        sigma_total=sigma_total
    )

    print(f"  [SAVED] {out_npz}")
    print(f"  Mean Disagreement (|mu_op - mu_ctx|): {np.mean(disagreement):.4f}")
    print(f"  Median Total Uncertainty sigma_mu(x):  {np.median(sigma_total):.4f}")
    print(f"  90th percentile Uncertainty:           {np.quantile(sigma_total, 0.90):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_uncertainty_model()
