"""
Stage 45 - Step 11: Leave-One-Complex-Out (LOCO) Cross-Validation
Evaluates the winning candidate model across all 276 unique PDB complexes.
Outputs results/stage45/stage45_loco_summary.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45 import compute_metrics
from src.models.stage45.residual_transport import ResidualTransportModel

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_loco():
    print("=" * 70)
    print("STAGE 45 - STEP 11: LEAVE-ONE-COMPLEX-OUT (LOCO) CROSS-VALIDATION")
    print("=" * 70)

    res_data = np.load(OUTPUT_DIR / "stage45_oof_residuals.npz")
    y_true_oof = res_data["y_true_oof"]
    y_s41_oof = res_data["y_s41_oof"]
    c_pda_oof = res_data["c_pda_loco"]
    is_prot = res_data["is_protein_oof"]
    cids_oof = res_data["complex_ids_oof"]

    # Filter to protein mutations
    y_true_prot = y_true_oof[is_prot]
    y_s41_prot = y_s41_oof[is_prot]
    c_pda_prot = c_pda_oof[is_prot]
    cids_prot = cids_oof[is_prot]

    unique_complexes = np.unique(cids_prot)
    n_complexes = len(unique_complexes)
    print(f"Executing LOCO across {n_complexes} unique protein complexes...")

    with open(OUTPUT_DIR / "STAGE45_FROZEN_CONFIG.json") as f:
        cfg = json.load(f)
    win_cand = cfg["winning_candidate"]
    m_type = win_cand["model_type"]
    max_b = win_cand["max_beta"]

    y_loco_pred = np.zeros_like(y_s41_prot)
    loco_betas = []
    improved_c = 0
    degraded_c = 0
    unchanged_c = 0
    complex_delta_sses = []

    for cid in unique_complexes:
        val_mask = (cids_prot == cid)
        tr_mask = (cids_prot != cid)

        # Fit strictly on remaining complexes
        denom = np.sum(c_pda_prot[tr_mask] ** 2)
        numer = np.sum((y_true_prot[tr_mask] - y_s41_prot[tr_mask]) * c_pda_prot[tr_mask])
        b_unconstrained = numer / denom if denom > 0 else 0.0
        b_fit = float(np.clip(b_unconstrained, -max_b, max_b))
        loco_betas.append(b_fit)

        # Predict held out complex
        y_val_pred = y_s41_prot[val_mask] + b_fit * c_pda_prot[val_mask]
        y_loco_pred[val_mask] = y_val_pred

        # Complex delta SSE
        sse_val_s41 = float(np.sum((y_true_prot[val_mask] - y_s41_prot[val_mask]) ** 2))
        sse_val_s45 = float(np.sum((y_true_prot[val_mask] - y_val_pred) ** 2))
        dsse = sse_val_s45 - sse_val_s41
        complex_delta_sses.append(dsse)

        if dsse < -1e-5:
            improved_c += 1
        elif dsse > 1e-5:
            degraded_c += 1
        else:
            unchanged_c += 1

    # Overall LOCO metrics
    sst_prot = float(np.sum((y_true_prot - np.mean(y_true_prot)) ** 2))
    loco_sse = float(np.sum((y_true_prot - y_loco_pred) ** 2))
    loco_r2 = float(1.0 - loco_sse / sst_prot)
    base_sse = float(np.sum((y_true_prot - y_s41_prot) ** 2))
    base_r2 = float(1.0 - base_sse / sst_prot)

    summary = {
        "candidate_model": win_cand["name"],
        "n_complexes": n_complexes,
        "n_mutations": len(y_true_prot),
        "mean_loco_beta": float(np.mean(loco_betas)),
        "std_loco_beta": float(np.std(loco_betas)),
        "loco_r2": loco_r2,
        "loco_sse": loco_sse,
        "base_s41_r2": base_r2,
        "base_s41_sse": base_sse,
        "delta_r2": loco_r2 - base_r2,
        "delta_sse": loco_sse - base_sse,
        "improved_complexes": improved_c,
        "degraded_complexes": degraded_c,
        "unchanged_complexes": unchanged_c,
        "pct_improved": 100.0 * improved_c / n_complexes,
        "mean_complex_delta_sse": float(np.mean(complex_delta_sses)),
        "median_complex_delta_sse": float(np.median(complex_delta_sses)),
    }

    print(f"\nLOCO Results Summary:")
    print(f"  Delta SSE: {summary['delta_sse']:.4f}")
    print(f"  Delta R²:  {summary['delta_r2']:+.6f}")
    print(f"  Complexes: {improved_c} improved, {degraded_c} degraded, {unchanged_c} unchanged ({summary['pct_improved']:.1f}% improved)")
    print(f"  Mean Beta: {summary['mean_loco_beta']:.4f} +/- {summary['std_loco_beta']:.4f}")

    out_json = OUTPUT_DIR / "stage45_loco_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved LOCO summary to {out_json}")

    return summary

if __name__ == "__main__":
    run_loco()
