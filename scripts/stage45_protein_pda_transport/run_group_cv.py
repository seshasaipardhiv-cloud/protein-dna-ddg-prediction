"""
Stage 45 - Step 10: 5-Fold PDB GroupKFold Cross-Validation
Evaluates the winning candidate model strictly with PDB complex grouping.
Outputs results/stage45/stage45_group_cv_results.json.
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

def run_group_cv():
    print("=" * 70)
    print("STAGE 45 - STEP 10: 5-FOLD PDB GROUPKFOLD CROSS-VALIDATION")
    print("=" * 70)

    res_data = np.load(OUTPUT_DIR / "stage45_oof_residuals.npz")
    y_true_oof = res_data["y_true_oof"]
    y_s41_oof = res_data["y_s41_oof"]
    c_pda_oof = res_data["c_pda_5fold"]
    is_prot = res_data["is_protein_oof"]
    folds = res_data["folds"]
    cids_oof = res_data["complex_ids_oof"]

    # Read winning model from frozen config
    with open(OUTPUT_DIR / "STAGE45_FROZEN_CONFIG.json") as f:
        cfg = json.load(f)
    win_cand = cfg["winning_candidate"]
    m_type = win_cand["model_type"]
    max_b = win_cand["max_beta"]

    fold_metrics = []
    y_pred_all = np.copy(y_s41_oof)
    betas_by_fold = []

    for f in range(5):
        val_idx = (folds == f)
        tr_idx = (folds != f)

        # Check leakage
        tr_cids = set(cids_oof[tr_idx])
        val_cids = set(cids_oof[val_idx])
        leak = tr_cids.intersection(val_cids)
        assert len(leak) == 0, f"Fold {f+1} complex leakage detected: {leak}"

        model = ResidualTransportModel(model_type=m_type)
        b_fit = model.fit_beta(
            y_true=y_true_oof[tr_idx],
            y_s41=y_s41_oof[tr_idx],
            y_pda=c_pda_oof[tr_idx] + y_s41_oof[tr_idx],
            is_protein=is_prot[tr_idx],
            beta_bounds=(-max_b, max_b),
        )
        betas_by_fold.append(b_fit)

        y_p_val, _ = model.predict(
            y_s41=y_s41_oof[val_idx],
            y_pda=c_pda_oof[val_idx] + y_s41_oof[val_idx],
            is_protein=is_prot[val_idx],
        )
        y_pred_all[val_idx] = y_p_val

        # Fold metrics on protein
        val_prot = is_prot[val_idx]
        m_val = compute_metrics(y_true_oof[val_idx][val_prot], y_p_val[val_prot])
        m_base = compute_metrics(y_true_oof[val_idx][val_prot], y_s41_oof[val_idx][val_prot])

        fold_metrics.append({
            "fold": f + 1,
            "n_val_mutations": int(np.sum(val_prot)),
            "n_val_complexes": len(val_cids),
            "learned_beta": round(float(b_fit), 4),
            "val_sse_s45": round(float(m_val["sse"]), 4),
            "val_sse_s41": round(float(m_base["sse"]), 4),
            "delta_sse": round(float(m_val["sse"] - m_base["sse"]), 4),
            "val_r2_s45": round(float(m_val["r2"]), 6),
            "val_r2_s41": round(float(m_base["r2"]), 6),
            "delta_r2": round(float(m_val["r2"] - m_base["r2"]), 6),
        })

    # Overall OOF protein metrics
    m_all_s45 = compute_metrics(y_true_oof[is_prot], y_pred_all[is_prot])
    m_all_s41 = compute_metrics(y_true_oof[is_prot], y_s41_oof[is_prot])

    res = {
        "candidate_model": win_cand["name"],
        "fold_results": fold_metrics,
        "mean_learned_beta": float(np.mean(betas_by_fold)),
        "std_learned_beta": float(np.std(betas_by_fold)),
        "overall_protein_oof_s45": m_all_s45,
        "overall_protein_oof_s41": m_all_s41,
        "overall_delta_sse": float(m_all_s45["sse"] - m_all_s41["sse"]),
        "overall_delta_r2": float(m_all_s45["r2"] - m_all_s41["r2"]),
    }

    out_json = OUTPUT_DIR / "stage45_group_cv_results.json"
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved Group CV results to {out_json}")
    print(f"Overall OOF Delta SSE: {res['overall_delta_sse']:.4f}, Delta R2: {res['overall_delta_r2']:+.6f}")

    return res

if __name__ == "__main__":
    run_group_cv()
