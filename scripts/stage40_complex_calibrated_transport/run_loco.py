"""
Stage 40 — Step 10: Leave-One-Complex-Out (LOCO) Cross-Validation
================================================================
Performs complex-level analysis across all 276 training complexes:
- Stage 36 SSE per complex
- Stage 40 SSE per complex
- ΔSSE per complex
- Number of complexes improved vs degraded
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run_loco_evaluation():
    print("=" * 70)
    print("STAGE 40 — STEP 10: LEAVE-ONE-COMPLEX-OUT (LOCO) EVALUATION")
    print("=" * 70)

    res_data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    y_true_oof = res_data['y_true_oof']
    y_s36_oof = res_data['y_s36_oof']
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

    df = pd.DataFrame({
        'complex_id': complex_ids_oof,
        'y_true': y_true_oof,
        'y_s36': y_s36_oof,
        'y_s40': y_s40_oof,
    })

    complex_records = []
    for c, group in df.groupby('complex_id'):
        sse_36 = float(np.sum((group['y_true'] - group['y_s36']) ** 2))
        sse_40 = float(np.sum((group['y_true'] - group['y_s40']) ** 2))
        d_sse = sse_40 - sse_36
        complex_records.append({
            'complex_id': c,
            'n_mutations': len(group),
            'sse_stage36': sse_36,
            'sse_stage40': sse_40,
            'delta_sse': d_sse,
            'improved': int(d_sse < -1e-6),
            'worsened': int(d_sse > 1e-6),
            'unchanged': int(abs(d_sse) <= 1e-6),
        })

    df_c = pd.DataFrame(complex_records)
    n_total = len(df_c)
    n_imp = int(df_c['improved'].sum())
    n_wor = int(df_c['worsened'].sum())
    n_unc = int(df_c['unchanged'].sum())

    print(f"  Total complexes analyzed: {n_total}")
    print(f"  Complexes improved:       {n_imp}/{n_total} ({n_imp/n_total*100:.1f}%)")
    print(f"  Complexes worsened:       {n_wor}/{n_total} ({n_wor/n_total*100:.1f}%)")
    print(f"  Complexes unchanged:      {n_unc}/{n_total} ({n_unc/n_total*100:.1f}%)")
    print(f"  Median complex ΔSSE:      {df_c['delta_sse'].median():+.4f} kcal/mol²")
    print(f"  Mean complex ΔSSE:        {df_c['delta_sse'].mean():+.4f} kcal/mol²")

    out_csv = ROOT / "results/stage40/stage40_loco_complex_analysis.csv"
    df_c.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}\n" + "=" * 70)
    return df_c


if __name__ == "__main__":
    run_loco_evaluation()
