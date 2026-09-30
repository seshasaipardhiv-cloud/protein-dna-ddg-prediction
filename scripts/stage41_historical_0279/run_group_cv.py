"""
Stage 41 - 5-Fold PDB GroupKFold Cross-Validation
Evaluates candidate stacking strictly by PDB complex groupings on training data.
Outputs results/stage41/stage41_group_cv_results.json.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage41 import compute_metrics
from src.models.stage41.constrained_stack import ConstrainedMultiCandidateStacker

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_pdb_group_cv():
    data = np.load(OUTPUT_DIR / "stage41_candidate_matrices.npz", allow_pickle=True)
    y_true_oof = data["y_true_oof"]
    y_s36_oof = data["y_s36_oof"]
    e36_oof = data["e36_oof"]
    complex_ids_oof = data["complex_ids_oof"]
    C_oof = data["C_oof"] # [c1, c40]

    gkf = GroupKFold(n_splits=5)
    fold_metrics = []
    y_stacked_oof = np.zeros_like(y_s36_oof)
    betas_by_fold = []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(C_oof, e36_oof, groups=complex_ids_oof)):
        C_tr, e_tr = C_oof[train_idx], e36_oof[train_idx]
        C_val, e_val = C_oof[val_idx], e36_oof[val_idx]

        stacker = ConstrainedMultiCandidateStacker(method="bounded_lbfgs", max_beta=0.10)
        stacker.fit(C_tr, e_tr)
        betas = stacker.beta_
        betas_by_fold.append(betas.tolist())

        pred_corr_val = stacker.predict(C_val)
        y_stacked_val = y_s36_oof[val_idx] + pred_corr_val
        y_stacked_oof[val_idx] = y_stacked_val

        m_val = compute_metrics(y_true_oof[val_idx], y_stacked_val)
        m_base_val = compute_metrics(y_true_oof[val_idx], y_s36_oof[val_idx])

        fold_metrics.append({
            "fold": fold_idx + 1,
            "n_val": len(val_idx),
            "n_complexes_val": len(np.unique(complex_ids_oof[val_idx])),
            "betas": betas.tolist(),
            "r2_val": m_val["r2"],
            "sse_val": m_val["sse"],
            "r2_base": m_base_val["r2"],
            "sse_base": m_base_val["sse"],
            "delta_sse": m_val["sse"] - m_base_val["sse"],
        })

    # Overall OOF metrics
    m_oof_stacked = compute_metrics(y_true_oof, y_stacked_oof)
    m_oof_base = compute_metrics(y_true_oof, y_s36_oof)

    mean_betas = np.mean(betas_by_fold, axis=0).tolist()
    std_betas = np.std(betas_by_fold, axis=0).tolist()

    result = {
        "fold_results": fold_metrics,
        "mean_betas": mean_betas,
        "std_betas": std_betas,
        "overall_oof_stacked": m_oof_stacked,
        "overall_oof_baseline": m_oof_base,
        "overall_delta_sse": m_oof_stacked["sse"] - m_oof_base["sse"],
        "overall_delta_r2": m_oof_stacked["r2"] - m_oof_base["r2"],
    }

    with open(OUTPUT_DIR / "stage41_group_cv_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"Generated {OUTPUT_DIR / 'stage41_group_cv_results.json'}")
    print(f"Overall OOF Delta SSE: {result['overall_delta_sse']:.4f}, Delta R2: {result['overall_delta_r2']:.6f}")
    print(f"Mean learned betas: {mean_betas}, Std: {std_betas}")
    return result

if __name__ == "__main__":
    run_pdb_group_cv()
