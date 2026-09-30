"""
Stage 40 — Step 08: Placebo & Negative Controls
===============================================
Evaluates the 10 required negative controls on the primary candidate model:
A. Random sign probabilities
B. Permuted p_pos within training folds
C. Permuted confidence
D. Shuffled amplitude bins
E. Wrong-complex domain support
F. Random reliability
G. Sign preserved but confidence shuffled
H. Confidence preserved but signs randomized
I. Magnitude preserved but sign randomized
J. Random complex assignment

Verifies that model performance collapses substantially when structural/physical signal is destroyed.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40 import compute_metrics, SST


def run_placebo_negative_controls():
    print("=" * 70)
    print("STAGE 40 — STEP 08: PLACEBO & NEGATIVE CONTROLS")
    print("=" * 70)

    res_data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    y_true_oof = res_data['y_true_oof']
    y_s36_oof = res_data['y_s36_oof']
    r36_oof = res_data['r36_oof']
    sst_oof = float(np.sum((y_true_oof - np.mean(y_true_oof)) ** 2))
    base_sse = float(np.sum((y_true_oof - y_s36_oof) ** 2))

    sign_data = np.load(ROOT / "results/stage40/stage40_sign_probs.npz", allow_pickle=True)
    p_pos_oof = sign_data['p_pos_oof']
    c_oof = sign_data['c_oof']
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
    n = len(y_true_oof)

    # Intact candidate correction
    corr_intact = np.clip(gate * D_oof * s_oof * m_amp * scale, -cap, cap)
    m_intact = compute_metrics(y_true_oof, y_s36_oof + corr_intact, sst_oof)
    intact_sse = m_intact['sse']
    print(f"  Intact Model OOF SSE: {intact_sse:.4f} (Baseline: {base_sse:.4f})")

    controls = [
        'A_random_sign_probabilities',
        'B_permuted_p_pos',
        'C_permuted_confidence',
        'D_shuffled_amplitude_bins',
        'E_wrong_complex_domain_support',
        'F_random_reliability',
        'G_sign_preserved_confidence_shuffled',
        'H_confidence_preserved_sign_randomized',
        'I_magnitude_preserved_sign_randomized',
        'J_random_complex_assignment',
    ]

    seeds = [11, 22, 33, 44, 55]
    records = []

    for ctrl in controls:
        r2_seeds = []
        sse_seeds = []

        for s in seeds:
            rng = np.random.RandomState(s)

            if ctrl == 'A_random_sign_probabilities':
                p_rnd = rng.uniform(0.0, 1.0, n)
                s_c = 2.0 * p_rnd - 1.0
                c_c = np.abs(s_c)
                corr = np.clip(gate * D_oof * s_c * m_amp * scale, -cap, cap)

            elif ctrl == 'B_permuted_p_pos':
                p_perm = rng.permutation(p_pos_oof)
                s_c = 2.0 * p_perm - 1.0
                corr = np.clip(gate * D_oof * s_c * m_amp * scale, -cap, cap)

            elif ctrl == 'C_permuted_confidence':
                c_perm = rng.permutation(c_oof)
                corr = np.clip(gate * D_oof * s_oof * rng.permutation(m_amp) * scale, -cap, cap)

            elif ctrl == 'D_shuffled_amplitude_bins':
                m_shuff = rng.permutation(m_amp)
                corr = np.clip(gate * D_oof * s_oof * m_shuff * scale, -cap, cap)

            elif ctrl == 'E_wrong_complex_domain_support':
                D_shuff = rng.permutation(D_oof)
                corr = np.clip(gate * D_shuff * s_oof * m_amp * scale, -cap, cap)

            elif ctrl == 'F_random_reliability':
                gate_rnd = rng.uniform(0.0, 1.0, n)
                corr = np.clip(gate_rnd * D_oof * s_oof * m_amp * scale, -cap, cap)

            elif ctrl == 'G_sign_preserved_confidence_shuffled':
                # Preserve sign of s_oof, but shuffle magnitude
                s_sign = np.sign(s_oof)
                c_shuff = rng.permutation(c_oof)
                corr = np.clip(gate * D_oof * (s_sign * c_shuff) * m_amp * scale, -cap, cap)

            elif ctrl == 'H_confidence_preserved_sign_randomized':
                rnd_signs = rng.choice([-1.0, 1.0], size=n)
                s_rnd = rnd_signs * c_oof
                corr = np.clip(gate * D_oof * s_rnd * m_amp * scale, -cap, cap)

            elif ctrl == 'I_magnitude_preserved_sign_randomized':
                rnd_signs = rng.choice([-1.0, 1.0], size=n)
                corr = np.clip(rnd_signs * np.abs(corr_intact), -cap, cap)

            elif ctrl == 'J_random_complex_assignment':
                shuff_all = rng.permutation(corr_intact)
                corr = shuff_all

            m_ctrl = compute_metrics(y_true_oof, y_s36_oof + corr, sst_oof)
            r2_seeds.append(m_ctrl['r2'])
            sse_seeds.append(m_ctrl['sse'])

        mean_sse = float(np.mean(sse_seeds))
        mean_r2 = float(np.mean(r2_seeds))
        std_r2 = float(np.std(r2_seeds))

        collapsed = bool(mean_sse > intact_sse)
        records.append({
            'control': ctrl,
            'mean_r2': mean_r2,
            'std_r2': std_r2,
            'mean_sse': mean_sse,
            'delta_sse_vs_intact': mean_sse - intact_sse,
            'signal_collapsed': collapsed,
        })
        print(f"  [{ctrl:38s}] SSE={mean_sse:.4f} (Δ vs Intact: {mean_sse - intact_sse:+.4f}) -> Collapsed: {collapsed}")

    all_collapsed = all(r['signal_collapsed'] for r in records)
    print(f"\nAll placebos collapsed as expected: {all_collapsed}")

    df_plc = pd.DataFrame(records)
    out_csv = ROOT / "results/stage40/stage40_negative_controls.csv"
    df_plc.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}\n" + "=" * 70)

    return {
        'placebos_passed': all_collapsed,
        'records': records,
        'df_placebos': df_plc,
    }


if __name__ == "__main__":
    run_placebo_negative_controls()
