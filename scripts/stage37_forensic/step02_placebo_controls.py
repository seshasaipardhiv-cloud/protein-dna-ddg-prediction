"""
Stage 37 — Forensic Step 03–12: Full Placebo & Shuffle Control Matrix
======================================================================
Evaluates all required controls using the EXACT Stage36 pipeline with
physically meaningful features replaced by placebos or shuffled versions.

Controls evaluated:
  01  Stage35 baseline
  02  Stage36 true candidate
  03  Gaussian placebo A + True B
  04  True A + Gaussian placebo B
  05  Gaussian placebo A + Gaussian placebo B
  06  Shuffled-rows A + True B
  07  True A + Shuffled-rows B
  08  Within-complex shuffled A + True B
  09  True A + Within-complex shuffled B
  10  Cross-complex shuffled A + True B
  11  True A + Cross-complex shuffled B
  12  Sign-preserving shuffle A + True B
  13  True A + Sign-preserving shuffle B
  14  Shuffled residual targets (both channels retrained)
  15  Calibration-only: random predictor run through full nested OOF pipeline
  16  True A only (no Channel B)
  17  True B only (no Channel A)
  18  True A+B no clipping
  19  True A+B OOF-optimal alpha (unconstrained)
  20  True A+B conservative clipped (Stage36 delivered)
"""

import os, sys, json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from scipy.optimize import lsq_linear

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage37 import (
    compute_metrics, fuse_prediction,
    STAGE35_CHAMPION, STAGE36_CHAMPION, SST,
    make_gaussian_placebo, shuffle_rows,
    shuffle_within_complex, shuffle_across_complexes,
    sign_preserving_shuffle,
)
from src.models.stage36 import ChannelAModel, ChannelBHBondModel
from src.models.stage36 import CHANNEL_A_ALL_COLS, CHANNEL_B_HBOND_COLS


def train_and_predict(X_tr, X_bm, y_tr, ModelClass, seed=42):
    m = ModelClass(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=seed)
    m.fit(X_tr, y_tr)
    return m.predict(X_bm)


def oof_coeff_unconstrained(p_A_oof, p_B_oof, target):
    """Unconstrained least-squares coefficient estimation on OOF predictions."""
    c_A = p_A_oof - np.mean(p_A_oof)
    c_B = p_B_oof - np.mean(p_B_oof)
    M = np.column_stack([c_A, c_B])
    # OLS
    coeff, _, _, _ = np.linalg.lstsq(M, target, rcond=None)
    return float(coeff[0]), float(coeff[1])


def main():
    print("=" * 80)
    print("STAGE 37 — STEP 03-12: FULL PLACEBO & SHUFFLE CONTROL MATRIX")
    print("=" * 80)

    os.makedirs("results/stage37", exist_ok=True)
    os.makedirs("data/stage37", exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    df_s36 = pd.read_csv("results/stage36/STAGE36_PREDICTIONS.csv")
    y_true = df_s36['y_true'].values.astype(np.float64)
    y_s35 = df_s36['y_stage35'].values.astype(np.float64)
    y_s36 = df_s36['y_stage36_candidate'].values.astype(np.float64)
    complex_ids_bench = df_s36['complex_id'].values

    X_mcsm_tr = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_mcsm_bm = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    X_pda_tr = pd.read_parquet("data/stage34/pda_features_train.parquet")
    X_pda_bm = pd.read_parquet("data/stage34/pda_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    complex_ids_train = meta_train['pdb_id'].values

    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']

    # True channel benchmark predictions
    chA = np.load("data/stage36/channel_a_preds.npz")
    chB = np.load("data/stage36/channel_b_preds.npz")
    p_A_true_bm = chA['p_A_bench'].astype(np.float64)
    p_B_true_bm = chB['p_B_bench'].astype(np.float64)
    p_A_true_oof = chA['p_A_oof'].astype(np.float64)
    p_B_true_oof = chB['p_B_oof'].astype(np.float64)

    alpha_A = STAGE36_CHAMPION['alpha_A']
    alpha_B = STAGE36_CHAMPION['alpha_B']
    alpha_A_uncon, alpha_B_uncon = oof_coeff_unconstrained(p_A_true_oof, p_B_true_oof, r35)
    print(f"OOF unconstrained coefficients: alpha_A={alpha_A_uncon:.4f}, alpha_B={alpha_B_uncon:.4f}")

    rng = np.random.RandomState(42)
    N_bm = len(y_true)
    N_tr = len(r35)

    results = []

    def run_control(name, p_A_bm, p_B_bm, aA=alpha_A, aB=alpha_B, clip=1.0, note=""):
        y_pred = fuse_prediction(y_s35, p_A_bm, p_B_bm, aA, aB, clip_bound=clip)
        m = compute_metrics(y_true, y_pred)
        boot = None
        perm = None
        entry = {
            'name': name,
            'note': note,
            'alpha_A': aA,
            'alpha_B': aB,
            'clip': clip,
            **{k: round(v, 8) for k, v in m.items()},
            'delta_r2_vs_s35': round(m['r2'] - STAGE35_CHAMPION['R2'], 8),
            'delta_sse_vs_s35': round(m['sse'] - STAGE35_CHAMPION['SSE'], 4),
            'delta_r2_vs_s36': round(m['r2'] - STAGE36_CHAMPION['R2'], 8),
            'delta_sse_vs_s36': round(m['sse'] - STAGE36_CHAMPION['SSE'], 4),
        }
        return entry, y_pred

    # ── Control 01: Stage35 Baseline ─────────────────────────────────────────
    m35 = compute_metrics(y_true, y_s35)
    results.append({
        'name': 'Stage35 Baseline', 'note': 'Frozen champion', 'alpha_A': 0, 'alpha_B': 0, 'clip': 0,
        **{k: round(v, 8) for k, v in m35.items()},
        'delta_r2_vs_s35': 0.0, 'delta_sse_vs_s35': 0.0,
        'delta_r2_vs_s36': round(m35['r2'] - STAGE36_CHAMPION['R2'], 8),
        'delta_sse_vs_s36': round(m35['sse'] - STAGE36_CHAMPION['SSE'], 4),
    })

    # ── Control 02: Stage36 True Candidate ───────────────────────────────────
    entry, _ = run_control("Stage36 True (Delivered)", p_A_true_bm, p_B_true_bm,
                           alpha_A, alpha_B, 1.0, note="Exact Stage36 delivered config")
    results.append(entry)

    # ── Controls 03-05: Gaussian Placebos ────────────────────────────────────
    p_A_gauss = make_gaussian_placebo(p_A_true_bm, seed=42)
    p_B_gauss = make_gaussian_placebo(p_B_true_bm, seed=43)
    entry, _ = run_control("Gaussian Placebo A + True B", p_A_gauss, p_B_true_bm,
                           alpha_A, alpha_B, 1.0, note="Gaussian noise replacing Channel A")
    results.append(entry)

    entry, _ = run_control("True A + Gaussian Placebo B", p_A_true_bm, p_B_gauss,
                           alpha_A, alpha_B, 1.0, note="Gaussian noise replacing Channel B")
    results.append(entry)

    p_A_gauss2 = make_gaussian_placebo(p_A_true_bm, seed=101)
    p_B_gauss2 = make_gaussian_placebo(p_B_true_bm, seed=102)
    entry, _ = run_control("Gaussian Placebo A + Gaussian Placebo B", p_A_gauss2, p_B_gauss2,
                           alpha_A, alpha_B, 1.0, note="Both channels replaced by Gaussian noise")
    results.append(entry)

    # ── Controls 06-07: Shuffled rows ────────────────────────────────────────
    p_A_shuf = shuffle_rows(p_A_true_bm, seed=42)
    p_B_shuf = shuffle_rows(p_B_true_bm, seed=43)
    entry, _ = run_control("Shuffled-Rows A + True B", p_A_shuf, p_B_true_bm,
                           alpha_A, alpha_B, 1.0, note="Channel A benchmark predictions row-shuffled")
    results.append(entry)
    entry, _ = run_control("True A + Shuffled-Rows B", p_A_true_bm, p_B_shuf,
                           alpha_A, alpha_B, 1.0, note="Channel B benchmark predictions row-shuffled")
    results.append(entry)

    # ── Controls 08-09: Within-complex shuffle ────────────────────────────────
    p_A_wc = shuffle_within_complex(p_A_true_bm, complex_ids_bench, seed=42)
    p_B_wc = shuffle_within_complex(p_B_true_bm, complex_ids_bench, seed=43)
    entry, _ = run_control("Within-Complex Shuffled A + True B", p_A_wc, p_B_true_bm,
                           alpha_A, alpha_B, 1.0, note="Channel A shuffled within each PDB complex")
    results.append(entry)
    entry, _ = run_control("True A + Within-Complex Shuffled B", p_A_true_bm, p_B_wc,
                           alpha_A, alpha_B, 1.0, note="Channel B shuffled within each PDB complex")
    results.append(entry)

    # ── Controls 10-11: Cross-complex shuffle ─────────────────────────────────
    p_A_cc = shuffle_across_complexes(p_A_true_bm, complex_ids_bench, seed=42)
    p_B_cc = shuffle_across_complexes(p_B_true_bm, complex_ids_bench, seed=43)
    entry, _ = run_control("Cross-Complex Shuffled A + True B", p_A_cc, p_B_true_bm,
                           alpha_A, alpha_B, 1.0, note="Channel A vectors swapped between complexes")
    results.append(entry)
    entry, _ = run_control("True A + Cross-Complex Shuffled B", p_A_true_bm, p_B_cc,
                           alpha_A, alpha_B, 1.0, note="Channel B vectors swapped between complexes")
    results.append(entry)

    # ── Controls 12-13: Sign-preserving shuffle ───────────────────────────────
    p_A_sp = sign_preserving_shuffle(p_A_true_bm, seed=42)
    p_B_sp = sign_preserving_shuffle(p_B_true_bm, seed=43)
    entry, _ = run_control("Sign-Preserving Shuffle A + True B", p_A_sp, p_B_true_bm,
                           alpha_A, alpha_B, 1.0, note="Channel A magnitude-shuffled, sign preserved")
    results.append(entry)
    entry, _ = run_control("True A + Sign-Preserving Shuffle B", p_A_true_bm, p_B_sp,
                           alpha_A, alpha_B, 1.0, note="Channel B magnitude-shuffled, sign preserved")
    results.append(entry)

    # ── Control 14: Shuffled residual targets (retrain both channels) ─────────
    print("Running control 14: Shuffled residual targets (retraining)...")
    r35_shuf = rng.permutation(r35)
    p_A_shuf_y = train_and_predict(X_mcsm_tr[CHANNEL_A_ALL_COLS],
                                    X_mcsm_bm[CHANNEL_A_ALL_COLS], r35_shuf, ChannelAModel)
    p_B_shuf_y = train_and_predict(X_pda_tr[CHANNEL_B_HBOND_COLS],
                                    X_pda_bm[CHANNEL_B_HBOND_COLS], r35_shuf, ChannelBHBondModel)
    entry, _ = run_control("Shuffled Residual Targets (retrained)", p_A_shuf_y, p_B_shuf_y,
                           alpha_A, alpha_B, 1.0, note="Both channels retrained on permuted r35")
    results.append(entry)

    # ── Control 15: Calibration-only – random predictor through full OOF pipeline ──
    print("Running control 15: Calibration-only control (random predictor through OOF)...")
    # Generate random benchmark predictions matching scale of real ones
    p_A_rand_bm = rng.randn(N_bm) * np.std(p_A_true_bm)
    p_B_rand_bm = rng.randn(N_bm) * np.std(p_B_true_bm)
    # For OOF: generate random training predictions to fit alphas
    p_A_rand_oof = rng.randn(N_tr) * np.std(p_A_true_oof)
    p_B_rand_oof = rng.randn(N_tr) * np.std(p_B_true_oof)
    aA_rand, aB_rand = oof_coeff_unconstrained(p_A_rand_oof, p_B_rand_oof, r35)
    aA_rand = float(np.clip(aA_rand, 0.0, 0.10))
    aB_rand = float(np.clip(aB_rand, 0.0, 0.10))
    entry, _ = run_control("Calibration-Only (Random + OOF fitted alphas)", p_A_rand_bm, p_B_rand_bm,
                           aA_rand, aB_rand, 1.0,
                           note=f"Gaussian noise with OOF-fitted alphas aA={aA_rand:.4f}, aB={aB_rand:.4f}")
    results.append(entry)

    # ── Controls 16-17: Single channel ───────────────────────────────────────
    p_zero = np.zeros(N_bm)
    entry, _ = run_control("True A Only (no Channel B)", p_A_true_bm, p_zero,
                           alpha_A, 0.0, 1.0, note="Only Channel A applied")
    results.append(entry)
    entry, _ = run_control("True B Only (no Channel A)", p_zero, p_B_true_bm,
                           0.0, alpha_B, 1.0, note="Only Channel B applied")
    results.append(entry)

    # ── Controls 18-20: Coefficient / clipping variants ──────────────────────
    entry, _ = run_control("True A+B No Clipping", p_A_true_bm, p_B_true_bm,
                           alpha_A, alpha_B, clip=-1, note="No clipping applied")
    results.append(entry)
    # No-clip by using very large clip bound
    y_noclip = y_s35 + alpha_A * (p_A_true_bm - np.mean(p_A_true_bm)) + alpha_B * (p_B_true_bm - np.mean(p_B_true_bm))
    m_noclip = compute_metrics(y_true, y_noclip)
    results.append({
        'name': 'True A+B No Clipping (direct)', 'note': 'Zero clip bound', 'alpha_A': alpha_A, 'alpha_B': alpha_B, 'clip': 0,
        **{k: round(v, 8) for k, v in m_noclip.items()},
        'delta_r2_vs_s35': round(m_noclip['r2'] - STAGE35_CHAMPION['R2'], 8),
        'delta_sse_vs_s35': round(m_noclip['sse'] - STAGE35_CHAMPION['SSE'], 4),
        'delta_r2_vs_s36': round(m_noclip['r2'] - STAGE36_CHAMPION['R2'], 8),
        'delta_sse_vs_s36': round(m_noclip['sse'] - STAGE36_CHAMPION['SSE'], 4),
    })

    # OOF unconstrained coefficients
    entry, _ = run_control("True A+B OOF-Unconstrained Alpha", p_A_true_bm, p_B_true_bm,
                           alpha_A_uncon, alpha_B_uncon, 1.0,
                           note=f"OOF unconstrained: aA={alpha_A_uncon:.4f}, aB={alpha_B_uncon:.4f}")
    results.append(entry)

    # ── Save ablation table ───────────────────────────────────────────────────
    df_results = pd.DataFrame(results)
    df_results.to_csv("results/stage37/stage37_placebo_results.csv", index=False)
    print("\n[Forensic Placebo Ablation Table]")
    cols = ['name', 'r2', 'sse', 'delta_r2_vs_s35', 'delta_sse_vs_s35', 'delta_r2_vs_s36', 'delta_sse_vs_s36']
    print(df_results[cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nSaved: results/stage37/stage37_placebo_results.csv")
    print("Step 03-12 complete.\n")


if __name__ == '__main__':
    main()
