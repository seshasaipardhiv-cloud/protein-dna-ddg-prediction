"""
Stage 37 — Forensic Step 05: Bootstrap, Permutation & Cross-Complex Tests
==========================================================================
Runs:
  1. Paired bootstrap (2000 iterations) for Stage36 vs Stage35
  2. Paired permutation test (10,000 iterations) for Stage36 vs Stage35
  3. Independent permutation test (shuffle labels)
  4. Cross-complex generalization: hold out each complex, test Stage36 improvement
  5. FDR-corrected multiple testing across all placebo controls
"""

import os, sys, json
import numpy as np
import pandas as pd
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage37 import (
    compute_metrics, STAGE35_CHAMPION, STAGE36_CHAMPION, SST,
    paired_bootstrap, paired_permutation, fdr_bh,
)


def main():
    print("=" * 80)
    print("STAGE 37 — STEP 05: BOOTSTRAP, PERMUTATION, CROSS-COMPLEX TESTS")
    print("=" * 80)

    os.makedirs("results/stage37", exist_ok=True)

    df = pd.read_csv("results/stage36/STAGE36_PREDICTIONS.csv")
    y_true = df['y_true'].values.astype(np.float64)
    y_s35 = df['y_stage35'].values.astype(np.float64)
    y_s36 = df['y_stage36_candidate'].values.astype(np.float64)
    complex_ids = df['complex_id'].values

    # ── 1. Paired bootstrap ──────────────────────────────────────────────────
    print("Running paired bootstrap (2000 iterations)...")
    boot = paired_bootstrap(y_true, y_s35, y_s36, n_boot=2000, seed=42)
    print(f"  Observed ΔR²: {boot['obs_delta_r2']:+.6f}")
    print(f"  95% CI: [{boot['ci95_r2'][0]:+.6f}, {boot['ci95_r2'][1]:+.6f}]")
    print(f"  Fraction of bootstrap samples showing improvement: {boot['improved_frac']:.4f}")
    sig_boot = boot['ci95_r2'][0] > 0
    print(f"  Bootstrap significant at 95%: {sig_boot}")

    # ── 2. Paired permutation test ────────────────────────────────────────────
    print("Running paired permutation test (10,000 iterations)...")
    perm = paired_permutation(y_true, y_s35, y_s36, n_perm=10000, seed=42)
    print(f"  Observed mean squared error diff: {perm['obs_mean_diff']:+.6f}")
    print(f"  Permutation p-value: {perm['p_value']:.6f}")
    print(f"  Significant (p < 0.05): {perm['significant']}")

    # ── 3. Label shuffle permutation ──────────────────────────────────────────
    print("Running label shuffle permutation (10,000 iterations)...")
    rng = np.random.RandomState(42)
    se_s36 = (y_true - y_s36) ** 2
    obs_sse_s36 = float(np.sum(se_s36))
    null_sse_vals = np.zeros(10000)
    for i in range(10000):
        y_shuf = rng.permutation(y_true)
        null_sse_vals[i] = float(np.sum((y_shuf - y_s36) ** 2))
    p_label = float(np.mean(null_sse_vals <= obs_sse_s36))
    print(f"  Label shuffle p-value: {p_label:.4f}")

    # ── 4. Cross-complex leave-one-complex-out ────────────────────────────────
    print("Running cross-complex leave-one-out...")
    unique_complexes = np.unique(complex_ids)
    cross_complex_results = []
    for cid in unique_complexes:
        mask = complex_ids == cid
        mask_out = ~mask
        if np.sum(mask) < 2:
            continue
        # SST for this complex
        yt = y_true[mask]
        yb = y_s35[mask]
        yc = y_s36[mask]
        sst_c = float(np.sum((yt - np.mean(yt)) ** 2))
        sse_b = float(np.sum((yt - yb) ** 2))
        sse_c = float(np.sum((yt - yc) ** 2))
        r2_b = 1 - sse_b / max(sst_c, 1e-8)
        r2_c = 1 - sse_c / max(sst_c, 1e-8)
        cross_complex_results.append({
            'complex_id': cid,
            'n_mutations': int(np.sum(mask)),
            'r2_s35': round(r2_b, 6),
            'r2_s36': round(r2_c, 6),
            'delta_r2': round(r2_c - r2_b, 6),
            'sse_s35': round(sse_b, 4),
            'sse_s36': round(sse_c, 4),
            'delta_sse': round(sse_c - sse_b, 4),
            'stage36_improves': sse_c < sse_b,
        })
    df_cc = pd.DataFrame(cross_complex_results)
    df_cc.to_csv("results/stage37/stage37_cross_complex.csv", index=False)

    n_improve = int(df_cc['stage36_improves'].sum())
    n_total = len(df_cc)
    frac_improve = n_improve / n_total
    print(f"  Stage36 improves in {n_improve}/{n_total} ({frac_improve:.1%}) of complexes")
    print(f"  Mean ΔR² across complexes: {df_cc['delta_r2'].mean():+.6f}")
    print(f"  Weighted ΔR² (by n_mutations): {np.average(df_cc['delta_r2'], weights=df_cc['n_mutations']):+.6f}")

    # ── 5. FDR-corrected multiple testing ────────────────────────────────────
    # Run bootstrap CI test for each placebo
    df_placebo = pd.read_csv("results/stage37/stage37_placebo_results.csv")
    print("\nRunning bootstrap for all placebo controls for FDR correction...")
    placebo_p_values = []
    placebo_names = []

    # Load channel preds for reconstruction
    chA = np.load("data/stage36/channel_a_preds.npz")
    chB = np.load("data/stage36/channel_b_preds.npz")
    p_A = chA['p_A_bench'].astype(np.float64)
    p_B = chB['p_B_bench'].astype(np.float64)

    from src.models.stage37 import (
        make_gaussian_placebo, shuffle_rows,
        shuffle_within_complex, shuffle_across_complexes, sign_preserving_shuffle,
    )

    controls = [
        ("Stage36 True", p_A, p_B, 0.02, 0.01),
        ("Gaussian Placebo A+B", make_gaussian_placebo(p_A, 42), make_gaussian_placebo(p_B, 43), 0.02, 0.01),
        ("Shuffled-Rows A+B", shuffle_rows(p_A, 42), shuffle_rows(p_B, 43), 0.02, 0.01),
        ("Within-Complex Shuffled A+B", shuffle_within_complex(p_A, complex_ids, 42), shuffle_within_complex(p_B, complex_ids, 43), 0.02, 0.01),
        ("Cross-Complex Shuffled A+B", shuffle_across_complexes(p_A, complex_ids, 42), shuffle_across_complexes(p_B, complex_ids, 43), 0.02, 0.01),
        ("Sign-Preserving Shuffle A+B", sign_preserving_shuffle(p_A, 42), sign_preserving_shuffle(p_B, 43), 0.02, 0.01),
    ]

    control_boot_results = []
    for name, pA_c, pB_c, aA, aB in controls:
        c_A = pA_c - np.mean(pA_c)
        c_B = pB_c - np.mean(pB_c)
        c_A = np.clip(c_A, -1.0, 1.0)
        c_B = np.clip(c_B, -1.0, 1.0)
        y_cand = y_s35 + aA * c_A + aB * c_B
        b = paired_bootstrap(y_true, y_s35, y_cand, n_boot=2000, seed=42)
        p_b = paired_permutation(y_true, y_s35, y_cand, n_perm=2000, seed=42)
        control_boot_results.append({
            'name': name,
            'delta_r2': round(b['obs_delta_r2'], 8),
            'ci95_r2_lo': round(b['ci95_r2'][0], 8),
            'ci95_r2_hi': round(b['ci95_r2'][1], 8),
            'improved_frac': round(b['improved_frac'], 4),
            'perm_p_value': round(p_b['p_value'], 6),
            'boot_significant': b['ci95_r2'][0] > 0,
            'perm_significant': p_b['significant'],
        })
        placebo_p_values.append(p_b['p_value'])
        placebo_names.append(name)

    # FDR correction
    q_values = fdr_bh(placebo_p_values)
    for i, row in enumerate(control_boot_results):
        row['q_value_bh'] = round(q_values[i], 6)
        row['fdr_significant'] = q_values[i] < 0.05

    df_ctrl_stats = pd.DataFrame(control_boot_results)
    df_ctrl_stats.to_csv("results/stage37/stage37_control_stats.csv", index=False)

    print(df_ctrl_stats[['name', 'delta_r2', 'perm_p_value', 'q_value_bh', 'fdr_significant']].to_string(index=False))

    # ── Save summary ─────────────────────────────────────────────────────────
    summary = {
        "bootstrap": {**boot, 'significant_95': sig_boot},
        "permutation": perm,
        "label_shuffle_p": p_label,
        "cross_complex": {
            "n_total_complexes": n_total,
            "n_complexes_improved": n_improve,
            "fraction_improved": frac_improve,
            "mean_delta_r2": float(df_cc['delta_r2'].mean()),
            "weighted_delta_r2": float(np.average(df_cc['delta_r2'], weights=df_cc['n_mutations'])),
        },
        "fdr_corrections": {row['name']: {'q': row['q_value_bh'], 'sig': row['fdr_significant']} for row in control_boot_results},
    }
    with open("results/stage37/stage37_statistical_tests.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved: results/stage37/stage37_statistical_tests.json, stage37_cross_complex.csv, stage37_control_stats.csv")
    print("Step 05 complete.\n")


if __name__ == '__main__':
    main()
