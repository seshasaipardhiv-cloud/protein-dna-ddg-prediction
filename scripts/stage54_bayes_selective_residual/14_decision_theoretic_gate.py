"""
Stage 54 - Step 14: Decision-Theoretic Risk Gate & Abstention Mechanism
Constructs the core Stage 54 selective decision mechanism:
    G_risk(x) = 2 * c(x) * mu_safe(x) - c(x)^2 > 0
Applies strict abstention (c(x) = 0) whenever the expected squared-error improvement
is non-positive under conformal uncertainty.
Produces results/stage54/stage54_decision_gate.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics
from src.models.stage54.posterior import compute_decision_theoretic_correction


def run_decision_theoretic_gate():
    print("=" * 80)
    print("STAGE 54 - STEP 14: DECISION-THEORETIC RISK GATE & ABSTENTION")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    folds = dev_data["folds"]

    dr_data = np.load(STAGE54_RESULTS_DIR / "stage54_doubly_robust.npz", allow_pickle=True)
    mu_DR = dr_data["mu_DR"]

    conf_data = np.load(STAGE54_RESULTS_DIR / "stage54_conformal_intervals.npz", allow_pickle=True)
    mu_safe = conf_data["mu_safe"]

    sign_data = np.load(STAGE54_RESULTS_DIR / "stage54_sign_probability.npz", allow_pickle=True)
    S_sign = sign_data["S_sign"]

    base_sse = float(np.sum((y_true - y_s53)**2))

    # Apply decision-theoretic gate
    gate_res = compute_decision_theoretic_correction(
        mu_est=mu_DR,
        mu_safe=mu_safe,
        sign_score=S_sign,
        lam=0.25,
        c_max=0.03,
        sign_thresh=0.05
    )

    c_proposed = gate_res["c_proposed"]
    c_final = gate_res["c_final"]
    exp_gain = gate_res["expected_gain"]
    is_active = gate_res["is_active"]

    m_gated = compute_metrics(y_true, y_s53 + c_final)
    d_sse_gated = m_gated["sse"] - base_sse

    df_gate = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "mu_DR": mu_DR,
        "mu_safe": mu_safe,
        "S_sign": S_sign,
        "c_proposed": c_proposed,
        "expected_gain": exp_gain,
        "is_active": is_active,
        "c_final": c_final,
        "fold": folds
    })

    out_csv = STAGE54_RESULTS_DIR / "stage54_decision_gate.csv"
    df_gate.to_csv(out_csv, index=False)

    n_act = int(np.sum(is_active))
    n_tot = len(is_active)

    print(f"  [SAVED] {out_csv} ({n_tot} rows)")
    print(f"  Active mutations (correction applied): {n_act}/{n_tot} ({n_act/n_tot*100:.1f}%)")
    print(f"  Abstained mutations (c = 0):           {n_tot - n_act}/{n_tot} ({(n_tot - n_act)/n_tot*100:.1f}%)")
    print(f"  Gated Development Delta SSE vs S53:    {d_sse_gated:+.4f} (r={m_gated['pearson_r']:.4f})")
    print(f"  Median |c_final|:                     {np.median(np.abs(c_final)):.5f}")
    print(f"  95th percentile |c_final|:            {np.quantile(np.abs(c_final), 0.95):.5f}")
    print("=" * 80)


if __name__ == "__main__":
    run_decision_theoretic_gate()
