"""
Stage 51 - Step 10: LOCO (Leave-One-Complex-Out) Stability Validation
Validates transport signal stability at the complex level.

For the winning candidate from Step 09:
  - Run LOCO on the full development pool
  - Check if contact residual improvement holds across complexes
  - Report per-complex delta-SSE

Outputs:
  - results/stage51/stage51_loco_summary.csv
  - results/stage51/stage51_loco_stability.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor
from sklearn.isotonic import IsotonicRegression

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR, compute_dev_r2


def apply_candidate(winner_type, winner_params, y41_ho, c_ho, c_tr_full, e41_tr_full):
    """Apply the winning candidate's transport to held-out data."""
    if winner_type == "sign_only":
        beta = winner_params.get("beta", 0.10)
        return y41_ho + beta * np.sign(c_ho)
    elif winner_type == "clipped_linear":
        beta = winner_params.get("beta", 0.10)
        clip_val = winner_params.get("clip_val", 1.0)
        return y41_ho + np.clip(beta * c_ho, -clip_val, clip_val)
    elif winner_type == "median_amplitude":
        beta = winner_params.get("beta", 0.0)
        return y41_ho + beta * c_ho
    elif winner_type == "huber_regression":
        beta = winner_params.get("beta", 0.0)
        return y41_ho + beta * c_ho
    elif winner_type == "rank_normalized":
        gamma = winner_params.get("gamma", 0.30)
        sorted_abs_c_tr = np.sort(np.abs(c_tr_full))
        N_tr = len(sorted_abs_c_tr)
        rank_ho = np.array([
            np.searchsorted(sorted_abs_c_tr, abs_c) / N_tr
            for abs_c in np.abs(c_ho)
        ])
        return y41_ho + gamma * rank_ho * np.sign(c_ho)
    elif winner_type == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(c_tr_full, e41_tr_full)
        return y41_ho + iso.predict(c_ho)
    elif winner_type == "conservative_sign":
        beta = winner_params.get("beta", 0.0)
        return y41_ho + beta * np.sign(c_ho)
    elif winner_type == "stage47_frozen":
        # Load Stage47 delta coefficient (default ~0.0333)
        cfg_path = PROJECT_ROOT / "results" / "stage47" / "STAGE47_FROZEN_CONFIG.json"
        with open(cfg_path) as f:
            s47_cfg = json.load(f)
        coefs = s47_cfg.get("stage47_contact_coefficients", [0.0333])
        if isinstance(coefs, list):
            coefs = np.array(coefs)
        delta = coefs[0] * c_ho if len(coefs) == 1 else coefs[0] * c_ho + coefs[1] * c_ho**2
        return y41_ho + delta
    else:
        return y41_ho.copy()


def run_loco_validation():
    print("=" * 80)
    print("STAGE 51 - STEP 10: LOCO STABILITY VALIDATION")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load candidate selection
    sel_path = STAGE51_RESULTS_DIR / "stage51_candidate_selection.json"
    with open(sel_path, "r") as f:
        selection = json.load(f)

    decision = selection["decision"]
    winner_params = selection.get("full_fit_params", {})
    winner_type = winner_params.get("type", "none") if winner_params else "none"
    winner_id = selection["winner_candidate_id"]

    print(f"Decision: {decision}")
    print(f"Winner candidate: [{winner_id}] type={winner_type}")

    if decision == "STOP":
        print("NO_IMPROVEMENT decision — running LOCO on Stage41 baseline only for reference.")

    # 2. Load data
    feat_data = np.load(STAGE51_RESULTS_DIR / "stage51_contact_features.npz", allow_pickle=True)
    X_tr_A   = feat_data["X_tr_A"].astype(np.float64)
    e41_tr   = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr  = feat_data["cids_tr"]
    c_tr     = X_tr_A[:, 0]

    unique_cids = np.unique(cids_tr)
    print(f"\nRunning LOCO across {len(unique_cids)} complexes...")

    records = []
    for cid in unique_cids:
        mask_ho = cids_tr == cid
        mask_tr = ~mask_ho

        y41_ho  = y_s41_tr[mask_ho]
        e41_ho  = e41_tr[mask_ho]
        c_ho    = c_tr[mask_ho]
        y_true  = y41_ho + e41_ho
        c_tr_fold    = c_tr[mask_tr]
        e41_tr_fold  = e41_tr[mask_tr]

        sse_s41 = float(np.sum(e41_ho ** 2))

        if decision == "PROCEED":
            y_pred = apply_candidate(
                winner_type, winner_params, y41_ho, c_ho, c_tr_fold, e41_tr_fold
            )
        else:
            y_pred = y41_ho.copy()

        sse_s51 = float(np.sum((y_true - y_pred) ** 2))
        delta_sse = sse_s51 - sse_s41
        n_mutations = int(mask_ho.sum())

        records.append({
            "complex_id": cid,
            "n_mutations": n_mutations,
            "sse_stage41": sse_s41,
            "sse_stage51": sse_s51,
            "delta_sse": delta_sse,
            "per_mutation_delta": delta_sse / max(n_mutations, 1),
            "improves": delta_sse < 0.0
        })

    df_loco = pd.DataFrame(records)
    out_csv = STAGE51_RESULTS_DIR / "stage51_loco_summary.csv"
    df_loco.to_csv(out_csv, index=False)

    # Aggregate
    total_sse_s41 = float(df_loco["sse_stage41"].sum())
    total_sse_s51 = float(df_loco["sse_stage51"].sum())
    total_delta   = total_sse_s51 - total_sse_s41
    frac_improving = float((df_loco["delta_sse"] < 0).mean())

    print(f"\nLOCO Summary:")
    print(f"  Total Stage41 SSE: {total_sse_s41:.4f}")
    print(f"  Total Stage51 SSE: {total_sse_s51:.4f}")
    print(f"  Delta SSE:         {total_delta:+.4f}")
    print(f"  Fraction of complexes improved: {frac_improving:.3f}")

    stability = {
        "decision": decision,
        "winner_candidate_id": winner_id,
        "n_complexes": len(unique_cids),
        "total_loco_sse_stage41": total_sse_s41,
        "total_loco_sse_stage51": total_sse_s51,
        "total_loco_delta_sse": total_delta,
        "frac_complexes_improved": frac_improving,
        "median_per_mutation_delta": float(df_loco["per_mutation_delta"].median()),
        "sign_consistent": frac_improving > 0.5
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_loco_stability.json"
    with open(out_json, "w") as f:
        json.dump(stability, f, indent=2)

    print(f"\n[OK] LOCO results saved to: {out_csv}")
    print(f"[OK] Stability summary saved to: {out_json}")
    print("=" * 80)
    return stability


if __name__ == "__main__":
    run_loco_validation()
