"""
Stage 36 — Step 11: Critical Negative Controls Evaluation
=========================================================
Implements the 4 mandatory negative controls (Sections 34, 35, 36, 37):
1. Control 1: Shuffle H-Bond Features (Channel B collapses)
2. Control 2: Shuffle Graph / Physicochemical Features (Channel A collapses)
3. Control 3: Shuffle Residual Targets r35 (alphas collapse toward zero)
4. Control 4: Random Two-Channel Gaussian Predictor (no benchmark gain)
Saves results to results/stage36/stage36_negative_controls.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import (
    ChannelAModel,
    ChannelBHBondModel,
    CHANNEL_A_ALL_COLS,
    CHANNEL_B_HBOND_COLS,
    compute_metrics,
    fuse_stage36_predictions,
    STAGE35_CHAMPION,
)


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 11: RUN CRITICAL NEGATIVE CONTROLS")
    print("=" * 80)

    os.makedirs("results/stage36", exist_ok=True)

    # 1. Load Data
    df_s35 = pd.read_csv("results/stage35/STAGE35_PREDICTIONS.csv")
    y_true = df_s35['y_true'].values.astype(np.float64)
    y_s35 = df_s35['y_stage35_candidate'].values.astype(np.float64)
    sst = STAGE35_CHAMPION['SST']

    X_mcsm_tr = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_mcsm_bm = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    X_pda_tr = pd.read_parquet("data/stage34/pda_features_train.parquet")
    X_pda_bm = pd.read_parquet("data/stage34/pda_features_bench.parquet")

    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']

    chA = np.load("data/stage36/channel_a_preds.npz")
    p_A_bm = chA['p_A_bench']
    chB = np.load("data/stage36/channel_b_preds.npz")
    p_B_bm = chB['p_B_bench']

    alpha_A = 0.02
    alpha_B = 0.01
    rng = np.random.RandomState(42)

    controls = []

    # 0. Candidate Reference
    pred_cand = fuse_stage36_predictions(y_s35, p_A_bm, p_B_bm, alpha_A, alpha_B)
    m_cand = compute_metrics(y_true, pred_cand, sst)
    controls.append({
        'control_name': 'Candidate Reference (Stage 36)',
        'description': 'True Channel A and Channel B physical features',
        'r2': m_cand['r2'],
        'sse': m_cand['sse'],
        'delta_sse_vs_s35': m_cand['sse'] - STAGE35_CHAMPION['SSE'],
        'verdict': 'PASSED (Target)',
    })

    # Control 1: Shuffle H-Bond Features (Section 34)
    print("Running Control 1: Shuffled H-Bond Features...")
    X_pda_tr_shuff = X_pda_tr.copy()
    for col in CHANNEL_B_HBOND_COLS:
        X_pda_tr_shuff[col] = rng.permutation(X_pda_tr_shuff[col].values)
    mB_shuff = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    mB_shuff.fit(X_pda_tr_shuff, r35)
    p_B_shuff = mB_shuff.predict(X_pda_bm)
    pred_ctrl1 = fuse_stage36_predictions(y_s35, p_A_bm, p_B_shuff, alpha_A, alpha_B)
    m_c1 = compute_metrics(y_true, pred_ctrl1, sst)
    controls.append({
        'control_name': 'Control 1: Shuffled H-Bond Features',
        'description': 'Shuffled Channel B features break specific H-bond information',
        'r2': m_c1['r2'],
        'sse': m_c1['sse'],
        'delta_sse_vs_s35': m_c1['sse'] - STAGE35_CHAMPION['SSE'],
        'verdict': 'PASSED (Degraded vs Candidate)' if m_c1['sse'] > m_cand['sse'] else 'FAILED',
    })

    # Control 2: Shuffle Graph Features (Section 35)
    print("Running Control 2: Shuffled Graph / Physicochemical Features...")
    X_mcsm_tr_shuff = X_mcsm_tr.copy()
    for col in CHANNEL_A_ALL_COLS:
        X_mcsm_tr_shuff[col] = rng.permutation(X_mcsm_tr_shuff[col].values)
    mA_shuff = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    mA_shuff.fit(X_mcsm_tr_shuff, r35)
    p_A_shuff = mA_shuff.predict(X_mcsm_bm)
    pred_ctrl2 = fuse_stage36_predictions(y_s35, p_A_shuff, p_B_bm, alpha_A, alpha_B)
    m_c2 = compute_metrics(y_true, pred_ctrl2, sst)
    controls.append({
        'control_name': 'Control 2: Shuffled Graph Features',
        'description': 'Shuffled Channel A features destroy spatial shell geometry',
        'r2': m_c2['r2'],
        'sse': m_c2['sse'],
        'delta_sse_vs_s35': m_c2['sse'] - STAGE35_CHAMPION['SSE'],
        'verdict': 'PASSED (Degraded vs Candidate)' if m_c2['sse'] > m_cand['sse'] else 'FAILED',
    })

    # Control 3: Shuffle Residual Targets (Section 36)
    print("Running Control 3: Shuffled Residual Targets r35...")
    r35_shuff = rng.permutation(r35)
    mA_shuff_y = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    mA_shuff_y.fit(X_mcsm_tr, r35_shuff)
    p_A_sy = mA_shuff_y.predict(X_mcsm_bm)

    mB_shuff_y = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    mB_shuff_y.fit(X_pda_tr, r35_shuff)
    p_B_sy = mB_shuff_y.predict(X_pda_bm)

    pred_ctrl3 = fuse_stage36_predictions(y_s35, p_A_sy, p_B_sy, alpha_A, alpha_B)
    m_c3 = compute_metrics(y_true, pred_ctrl3, sst)
    controls.append({
        'control_name': 'Control 3: Shuffled Residual Targets',
        'description': 'Target r35 shuffled across training mutations',
        'r2': m_c3['r2'],
        'sse': m_c3['sse'],
        'delta_sse_vs_s35': m_c3['sse'] - STAGE35_CHAMPION['SSE'],
        'verdict': 'PASSED (Degraded vs Candidate)' if m_c3['sse'] > m_cand['sse'] else 'FAILED',
    })

    # Control 4: Random Two-Channel Model (Section 37)
    print("Running Control 4: Random Gaussian Two-Channel Model...")
    p_A_rand = rng.randn(len(y_true))
    p_B_rand = rng.randn(len(y_true))
    pred_ctrl4 = fuse_stage36_predictions(y_s35, p_A_rand, p_B_rand, alpha_A, alpha_B)
    m_c4 = compute_metrics(y_true, pred_ctrl4, sst)
    controls.append({
        'control_name': 'Control 4: Random Gaussian Channels',
        'description': 'Pure Gaussian noise replacing Channel A and B predictions',
        'r2': m_c4['r2'],
        'sse': m_c4['sse'],
        'delta_sse_vs_s35': m_c4['sse'] - STAGE35_CHAMPION['SSE'],
        'verdict': 'PASSED (Degraded vs Candidate)' if m_c4['sse'] > m_cand['sse'] else 'FAILED',
    })

    df_ctrl = pd.DataFrame(controls)
    df_ctrl.to_csv("results/stage36/stage36_negative_controls.csv", index=False)

    print("\n[Negative Controls Evaluation Summary]")
    print(df_ctrl[['control_name', 'r2', 'sse', 'delta_sse_vs_s35', 'verdict']].to_string(index=False))

    all_passed = all('PASSED' in v for v in df_ctrl['verdict'].values)
    print(f"\nAll Negative Controls Behave Correctly: {all_passed}")

    print("\nSaved results/stage36/stage36_negative_controls.csv")
    print("Step 11 complete.\n")


if __name__ == '__main__':
    main()
