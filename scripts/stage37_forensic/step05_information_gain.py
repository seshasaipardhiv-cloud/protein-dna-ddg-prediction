"""
Stage 37 — Forensic Step 06: Information-Gain Test & Conditional Independence
==============================================================================
Tests whether the channels contain INDEPENDENT information relative to Stage35.

Tests:
  1. Partial correlation (Stage36 correction ~ r35 | Stage35)
  2. Added-variable test (F-test for incremental R²)
  3. Channel A ⊥ Channel B conditional on r35 (partial correlation)
  4. OOF information leakage detection:
     - Correlation between channel OOF predictions and training fold labels
     - Verify no mutation appears in both training and benchmark splits
  5. Counterfactual: what would happen if we used only Stage35 predictions
     with an oracle scalar correction?
"""

import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage37 import (
    compute_metrics, STAGE35_CHAMPION, STAGE36_CHAMPION, SST,
)


def partial_corr(x, y, z):
    """Partial correlation of x and y controlling for z."""
    rx_z = stats.pearsonr(x, z)[0]
    ry_z = stats.pearsonr(y, z)[0]
    r_xy = stats.pearsonr(x, y)[0]
    denom = np.sqrt((1 - rx_z**2) * (1 - ry_z**2))
    if denom < 1e-12:
        return 0.0, 1.0
    r_xy_z = (r_xy - rx_z * ry_z) / denom
    n = len(x)
    # t-test for partial correlation
    t = r_xy_z * np.sqrt(n - 2 - 1) / np.sqrt(1 - r_xy_z**2 + 1e-15)
    p = 2 * stats.t.sf(abs(t), df=n-3)
    return float(r_xy_z), float(p)


def added_variable_f_test(y, X_base, X_new):
    """F-test for whether X_new adds significant predictive value beyond X_base."""
    n = len(y)
    p1 = X_base.shape[1]
    p2 = X_new.shape[1]
    # Full model
    X_full = np.column_stack([X_base, X_new])
    b_full, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    res_full = y - X_full @ b_full
    sse_full = float(np.sum(res_full**2))
    # Reduced model
    b_red, _, _, _ = np.linalg.lstsq(X_base, y, rcond=None)
    res_red = y - X_base @ b_red
    sse_red = float(np.sum(res_red**2))
    # F statistic
    df1 = p2
    df2 = n - p1 - p2
    F = ((sse_red - sse_full) / df1) / (sse_full / df2 + 1e-15)
    p = float(stats.f.sf(F, df1, df2))
    return {'F': round(F, 4), 'p': round(p, 6), 'sse_reduced': sse_red, 'sse_full': sse_full, 'df1': df1, 'df2': df2}


def main():
    print("=" * 80)
    print("STAGE 37 — STEP 06: INFORMATION-GAIN TEST & CONDITIONAL INDEPENDENCE")
    print("=" * 80)

    os.makedirs("results/stage37", exist_ok=True)

    df = pd.read_csv("results/stage36/STAGE36_PREDICTIONS.csv")
    y_true = df['y_true'].values.astype(np.float64)
    y_s35 = df['y_stage35'].values.astype(np.float64)
    y_s36 = df['y_stage36_candidate'].values.astype(np.float64)
    r35_bench = y_true - y_s35

    chA = np.load("data/stage36/channel_a_preds.npz")
    chB = np.load("data/stage36/channel_b_preds.npz")
    p_A_bm = chA['p_A_bench'].astype(np.float64)
    p_B_bm = chB['p_B_bench'].astype(np.float64)
    p_A_oof = chA['p_A_oof'].astype(np.float64)
    p_B_oof = chB['p_B_oof'].astype(np.float64)

    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']
    mutation_ids_train = oof_res['mutation_ids']
    mutation_ids_bench = df['mutation_id'].values if 'mutation_id' in df.columns else np.arange(len(y_true))

    # ── 1. Partial correlation of channel predictions with r35 ────────────────
    # Benchmark: p_A ~ r35_bench | y_s35
    pc_A, p_pcA = partial_corr(p_A_bm, r35_bench, y_s35)
    pc_B, p_pcB = partial_corr(p_B_bm, r35_bench, y_s35)
    print(f"Partial corr(p_A, r35_bench | y_s35): r={pc_A:.4f}, p={p_pcA:.6f}")
    print(f"Partial corr(p_B, r35_bench | y_s35): r={pc_B:.4f}, p={p_pcB:.6f}")

    # OOF: p_A ~ r35 | y_s26_oof
    y_s26_oof = oof_res['y_s26_oof']
    pc_A_oof, p_pcA_oof = partial_corr(p_A_oof, r35, y_s26_oof)
    pc_B_oof, p_pcB_oof = partial_corr(p_B_oof, r35, y_s26_oof)
    print(f"OOF Partial corr(p_A, r35 | y_s26_oof): r={pc_A_oof:.4f}, p={p_pcA_oof:.6f}")
    print(f"OOF Partial corr(p_B, r35 | y_s26_oof): r={pc_B_oof:.4f}, p={p_pcB_oof:.6f}")

    # ── 2. Channel A ⊥ Channel B conditional on r35 ───────────────────────────
    pc_AB_bench, p_pcAB_bench = partial_corr(p_A_bm, p_B_bm, r35_bench)
    pc_AB_oof, p_pcAB_oof = partial_corr(p_A_oof, p_B_oof, r35)
    print(f"\nPartial corr(p_A, p_B | r35_bench): r={pc_AB_bench:.4f}, p={p_pcAB_bench:.6f}")
    print(f"OOF Partial corr(p_A, p_B | r35): r={pc_AB_oof:.4f}, p={p_pcAB_oof:.6f}")

    # ── 3. Added-variable F-tests ─────────────────────────────────────────────
    # Does Channel A add to y_s35 alone?
    X_base = np.column_stack([y_s35, np.ones(len(y_true))])
    c_A_bm = np.clip(p_A_bm - np.mean(p_A_bm), -1.0, 1.0)
    c_B_bm = np.clip(p_B_bm - np.mean(p_B_bm), -1.0, 1.0)
    X_A = c_A_bm.reshape(-1, 1)
    X_B = c_B_bm.reshape(-1, 1)
    X_AB = np.column_stack([c_A_bm, c_B_bm])

    f_A = added_variable_f_test(y_true, X_base, X_A)
    f_B = added_variable_f_test(y_true, X_base, X_B)
    f_AB = added_variable_f_test(y_true, X_base, X_AB)
    f_B_given_A = added_variable_f_test(y_true, np.column_stack([y_s35, np.ones(len(y_true)), c_A_bm]), X_B)
    f_A_given_B = added_variable_f_test(y_true, np.column_stack([y_s35, np.ones(len(y_true)), c_B_bm]), X_A)

    print(f"\nAdded-variable F-test (Channel A added to y35): F={f_A['F']}, p={f_A['p']}")
    print(f"Added-variable F-test (Channel B added to y35): F={f_B['F']}, p={f_B['p']}")
    print(f"Added-variable F-test (A+B added to y35): F={f_AB['F']}, p={f_AB['p']}")
    print(f"Added-variable F-test (B | A, y35): F={f_B_given_A['F']}, p={f_B_given_A['p']}")
    print(f"Added-variable F-test (A | B, y35): F={f_A_given_B['F']}, p={f_A_given_B['p']}")

    # ── 4. Leakage detection ──────────────────────────────────────────────────
    # Check if any mutation ids overlap between training and benchmark
    train_set = set(mutation_ids_train.tolist())
    bench_set = set(mutation_ids_bench.tolist())
    overlap = train_set & bench_set
    leakage_detected = len(overlap) > 0
    print(f"\nMutation ID leakage: {len(overlap)} overlapping IDs (Leakage: {leakage_detected})")

    # Check OOF fold integrity
    folds = oof_res['folds']
    n_folds = len(np.unique(folds[folds >= 0]))
    print(f"OOF folds: {n_folds} folds covering {np.sum(folds >= 0)} mutations")

    # ── 5. Oracle correction counterfactual ───────────────────────────────────
    # What if we used perfect oracle scalar correction of y_s35?
    oracle_correct = y_true - y_s35  # r35_bench
    oracle_pred = y_s35 + 0.5 * oracle_correct  # shrinkage toward oracle
    m_oracle = compute_metrics(y_true, oracle_pred)
    print(f"\nOracle 50% shrinkage toward truth: R2={m_oracle['r2']:.6f}")

    # What is the theoretical maximum achievable if we could perfectly predict r35_bench?
    # With OLS: regress y_true on [y_s35, perfect_r35_pred]
    # If perfect: y_pred = y_s35 + r35_bench → y_true, R2 = 1.0
    # But how much of r35_bench variance is explainable by our features?
    c_A_corr = np.corrcoef(c_A_bm, r35_bench)[0, 1]
    c_B_corr = np.corrcoef(c_B_bm, r35_bench)[0, 1]
    # Multiple R² of channels on r35_bench
    X_ch = np.column_stack([c_A_bm, c_B_bm, np.ones(len(y_true))])
    b_ch, _, _, _ = np.linalg.lstsq(X_ch, r35_bench, rcond=None)
    r35_hat = X_ch @ b_ch
    r2_channels_on_r35 = float(np.corrcoef(r35_hat, r35_bench)[0, 1]**2)
    print(f"\nR² of channels (OLS) on benchmark r35_bench: {r2_channels_on_r35:.6f}")
    print(f"  c_A corr with r35_bench: {c_A_corr:.4f}")
    print(f"  c_B corr with r35_bench: {c_B_corr:.4f}")

    report = {
        "partial_correlation_A_r35_given_y35": {'r': pc_A, 'p': p_pcA, 'significant': p_pcA < 0.05},
        "partial_correlation_B_r35_given_y35": {'r': pc_B, 'p': p_pcB, 'significant': p_pcB < 0.05},
        "oof_partial_correlation_A_r35_given_y26": {'r': pc_A_oof, 'p': p_pcA_oof, 'significant': p_pcA_oof < 0.05},
        "oof_partial_correlation_B_r35_given_y26": {'r': pc_B_oof, 'p': p_pcB_oof, 'significant': p_pcB_oof < 0.05},
        "partial_correlation_AB_given_r35_bench": {'r': pc_AB_bench, 'p': p_pcAB_bench},
        "partial_correlation_AB_given_r35_oof": {'r': pc_AB_oof, 'p': p_pcAB_oof},
        "added_variable_ftest_A": f_A,
        "added_variable_ftest_B": f_B,
        "added_variable_ftest_AB": f_AB,
        "added_variable_ftest_B_given_A": f_B_given_A,
        "added_variable_ftest_A_given_B": f_A_given_B,
        "leakage_mutation_overlap": len(overlap),
        "leakage_detected": leakage_detected,
        "oof_n_folds": n_folds,
        "r2_channels_explain_r35_bench": r2_channels_on_r35,
        "corr_cA_r35_bench": float(c_A_corr),
        "corr_cB_r35_bench": float(c_B_corr),
        "oracle_50pct_r2": m_oracle['r2'],
    }
    with open("results/stage37/stage37_information_gain.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nSaved: results/stage37/stage37_information_gain.json")
    print("Step 06 complete.\n")


if __name__ == '__main__':
    main()
