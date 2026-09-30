"""
Stage 54 - Step 11: Doubly Robust Residual Fusion
Combines independent operator prior mu_op(x) and contextual posterior mu_ctx(x):
    mu_DR(x) = w(x) * mu_op(x) + (1 - w(x)) * mu_ctx(x)
where w(x) reflects operator sample support and model agreement.
Produces:
  - results/stage54/stage54_residual_posteriors.csv
  - results/stage54/stage54_doubly_robust.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics


def run_doubly_robust_fusion():
    print("=" * 80)
    print("STAGE 54 - STEP 11: DOUBLY ROBUST RESIDUAL FUSION")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    e_s53 = dev_data["e_stage53"]
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    folds = dev_data["folds"]

    op_data = np.load(STAGE54_RESULTS_DIR / "stage54_operator_prior.npz", allow_pickle=True)
    mu_op = op_data["mu_operator"]
    support = op_data["sample_support"]

    ctx_data = np.load(STAGE54_RESULTS_DIR / "stage54_contextual_model.npz", allow_pickle=True)
    mu_ctx = ctx_data["mu_context"]

    unc_data = np.load(STAGE54_RESULTS_DIR / "stage54_uncertainty_model.npz", allow_pickle=True)
    disagree = unc_data["disagreement"]

    # Reliability weight for operator model:
    # High when operator sample support is high AND disagreement is low
    w_op = (support / (support + 15.0)) * (1.0 / (1.0 + disagree))
    w_op = np.clip(w_op, 0.0, 0.85)

    # Doubly robust estimate
    mu_DR = w_op * mu_op + (1.0 - w_op) * mu_ctx

    # Save to NPZ
    out_npz = STAGE54_RESULTS_DIR / "stage54_doubly_robust.npz"
    np.savez_compressed(
        out_npz,
        mu_DR=mu_DR,
        w_op=w_op
    )

    # Assemble residual posteriors CSV
    df_post = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "y_true": y_true,
        "y_stage53": y_s53,
        "e_stage53": e_s53,
        "mu_operator": mu_op,
        "mu_context": mu_ctx,
        "mu_doubly_robust": mu_DR,
        "w_operator": w_op,
        "support": support,
        "disagreement": disagree,
        "fold": folds
    })
    out_csv = STAGE54_RESULTS_DIR / "stage54_residual_posteriors.csv"
    df_post.to_csv(out_csv, index=False)

    base_sse = float(np.sum((y_true - y_s53)**2))
    m_dr = compute_metrics(y_true, y_s53 + 0.1 * mu_DR)

    print(f"  [SAVED] {out_csv} ({len(df_post)} rows)")
    print(f"  [SAVED] {out_npz}")
    print(f"  Mean operator weight w(x): {np.mean(w_op):.4f} (max={np.max(w_op):.4f})")
    print(f"  Doubly-robust raw addition dSSE: {m_dr['sse'] - base_sse:+.4f} (r={m_dr['pearson_r']:.4f})")
    print("=" * 80)


if __name__ == "__main__":
    run_doubly_robust_fusion()
