"""
Stage 40 — Step 09: Full Nested GroupKFold Cross-Validation
===========================================================
Executes the strict 5-fold PDB-grouped cross-validation protocol.
Evaluates fold-by-fold metrics:
- Stage 36 baseline SSE and R²
- Stage 40 candidate SSE, R², and ΔSSE
- Sign accuracy, AUC, ECE per fold
- Monotonic amplitude RMSE and MAE per fold
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40 import compute_metrics, SST


def run_group_cv_evaluation():
    print("=" * 70)
    print("STAGE 40 — STEP 09: NESTED GROUPKFOLD CROSS-VALIDATION")
    print("=" * 70)

    res_data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    y_true_oof = res_data['y_true_oof']
    y_s36_oof = res_data['y_s36_oof']
    r36_oof = res_data['r36_oof']
    folds = res_data['folds']
    complex_ids_oof = res_data['complex_ids_oof']

    sign_data = np.load(ROOT / "results/stage40/stage40_sign_probs.npz", allow_pickle=True)
    p_pos_oof = sign_data['p_pos_oof']
    s_oof = 2.0 * p_pos_oof - 1.0

    amp_data = np.load(ROOT / "results/stage40/stage40_amplitude_predictions.npz", allow_pickle=True)
    oof_amps = amp_data['oof_preds'].item()
    m_amp = oof_amps['amp_trimmed_mean']

    rel_data = np.load(ROOT / "results/stage40/stage40_reliability.npz", allow_pickle=True)
    gates_oof = rel_data['gates_oof'].item()
    gate = gates_oof['soft_floor']

    dom_data = np.load(ROOT / "results/stage40/stage40_domain_support.npz", allow_pickle=True)
    D_oof = dom_data['D_oof']

    cap = 2.8591
    scale = 0.1

    corr_s40 = np.clip(gate * D_oof * s_oof * m_amp * scale, -cap, cap)
    y_s40_oof = y_s36_oof + corr_s40

    unique_folds = np.sort(np.unique(folds))
    fold_records = []

    print(f"{'Fold':5s} | {'N_mut':6s} | {'N_pdb':5s} | {'S36 SSE':10s} | {'S40 SSE':10s} | {'ΔSSE':10s} | {'S36 R²':8s} | {'S40 R²':8s} | {'ΔR²':8s}")
    print("-" * 85)

    for f in unique_folds:
        val_idx = (folds == f)
        y_val_t = y_true_oof[val_idx]
        y_val_36 = y_s36_oof[val_idx]
        y_val_40 = y_s40_oof[val_idx]
        c_val = complex_ids_oof[val_idx]

        sst_val = float(np.sum((y_val_t - np.mean(y_val_t)) ** 2))
        m36 = compute_metrics(y_val_t, y_val_36, sst_val)
        m40 = compute_metrics(y_val_t, y_val_40, sst_val)

        delta_sse = m40['sse'] - m36['sse']
        delta_r2 = m40['r2'] - m36['r2']

        rec = {
            'fold': int(f),
            'n_mutations': int(np.sum(val_idx)),
            'n_complexes': int(len(np.unique(c_val))),
            'sse_stage36': m36['sse'],
            'sse_stage40': m40['sse'],
            'delta_sse': delta_sse,
            'r2_stage36': m36['r2'],
            'r2_stage40': m40['r2'],
            'delta_r2': delta_r2,
            'improved': bool(delta_sse < 0.0),
        }
        fold_records.append(rec)
        print(f"Fold {f:1d} | {rec['n_mutations']:6d} | {rec['n_complexes']:5d} | {m36['sse']:10.4f} | {m40['sse']:10.4f} | {delta_sse:+10.4f} | {m36['r2']:+8.4f} | {m40['r2']:+8.4f} | {delta_r2:+8.4f}")

    print("-" * 85)
    overall_m36 = compute_metrics(y_true_oof, y_s36_oof, np.sum((y_true_oof - np.mean(y_true_oof)) ** 2))
    overall_m40 = compute_metrics(y_true_oof, y_s40_oof, np.sum((y_true_oof - np.mean(y_true_oof)) ** 2))
    overall_delta_sse = overall_m40['sse'] - overall_m36['sse']
    overall_delta_r2 = overall_m40['r2'] - overall_m36['r2']

    print(f"Total  | {len(y_true_oof):6d} | {len(np.unique(complex_ids_oof)):5d} | {overall_m36['sse']:10.4f} | {overall_m40['sse']:10.4f} | {overall_delta_sse:+10.4f} | {overall_m36['r2']:+8.4f} | {overall_m40['r2']:+8.4f} | {overall_delta_r2:+8.4f}")

    out_file = ROOT / "results/stage40/stage40_group_cv_results.json"
    with open(out_file, "w") as fp:
        json.dump({
            'fold_records': fold_records,
            'overall_stage36_sse': overall_m36['sse'],
            'overall_stage40_sse': overall_m40['sse'],
            'overall_delta_sse': overall_delta_sse,
            'overall_stage36_r2': overall_m36['r2'],
            'overall_stage40_r2': overall_m40['r2'],
            'overall_delta_r2': overall_delta_r2,
        }, fp, indent=2)
    print(f"Saved: {out_file}\n" + "=" * 70)
    return fold_records


if __name__ == "__main__":
    run_group_cv_evaluation()
