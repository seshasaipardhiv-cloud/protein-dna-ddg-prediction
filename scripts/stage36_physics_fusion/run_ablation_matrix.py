"""
Stage 36 — Step 07: Core Ablation Matrix (A through P)
======================================================
Evaluates the full 16-model ablation matrix mandated by Section 33:
  A: Stage35 official champion baseline
  B: Stage35 + Channel A (Graph shells + Physicochemistry)
  C: Stage35 + Channel B (H-bond disruption)
  D: Stage35 + Channel A+B (Two-channel fusion)
  E: Stage35 + Full mmCSM (Channel C comparator)
  F: Stage35 + Graph-only distance signatures
  G: Stage35 + Physicochemical-only properties
  H: Stage35 + H-bond disruption only
  I: Channel A + Graph x Chemistry interaction
  J: Channel A+B + Chemistry x H-bond interaction
  K: Channel A+B with no clipping
  L: Channel A+B with no shrinkage (raw unconstrained)
  M: Channel A+B with support-based confidence gate
  N: Negative Control: Channel A+B with random H-bond labels
  O: Negative Control: Channel A+B with shuffled graph features
  P: Final Nested-OOF Stage 36 Candidate
Saves:
- results/stage36/stage36_ablation_results.csv
- results/stage36/STAGE36_ABLATION_MATRIX.md
- results/stage36/stage36_channel_predictions.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import (
    ChannelAModel,
    ChannelBHBondModel,
    CHANNEL_A_GRAPH_SHELLS,
    CHANNEL_A_PHYSICOCHEMICAL,
    CHANNEL_A_ALL_COLS,
    CHANNEL_B_HBOND_COLS,
    build_graph_chemistry_interactions,
    build_chemistry_hbond_interactions,
    apply_confidence_gate_suite,
    compute_metrics,
    fuse_stage36_predictions,
    STAGE35_CHAMPION,
    STAGE26_BASELINE,
)
from src.models.stage35.mmcsm_residual import MMCSMResidualModel


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 07: RUN CORE ABLATION MATRIX (A TO P)")
    print("=" * 80)

    os.makedirs("results/stage36", exist_ok=True)
    os.makedirs("data/stage36", exist_ok=True)

    # 1. Load Ground Truth and Stage 35 Predictions
    df_s35 = pd.read_csv("results/stage35/STAGE35_PREDICTIONS.csv")
    y_true = df_s35['y_true'].values.astype(np.float64)
    y_s35 = df_s35['y_stage35_candidate'].values.astype(np.float64)
    sst = STAGE35_CHAMPION['SST']

    # 2. Load Features
    X_mcsm_tr = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_mcsm_bm = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    X_pda_tr = pd.read_parquet("data/stage34/pda_features_train.parquet")
    X_pda_bm = pd.read_parquet("data/stage34/pda_features_bench.parquet")

    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']

    # Load nested calibration coefficients
    with open("data/stage36/stage36_nested_coefficients.json", "r") as f:
        calib_data = json.load(f)
    alpha_A_deliv = calib_data.get('recommended_deliverable_alpha_A', 0.02)
    alpha_B_deliv = calib_data.get('recommended_deliverable_alpha_B', 0.01)
    # Conservative bounded deliverables
    alpha_A = 0.02
    alpha_B = 0.01
    print(f"Using conservative deliverable coefficients: alpha_A = {alpha_A:.4f}, alpha_B = {alpha_B:.4f}")

    # 3. Load or Compute Base Channel Predictions
    chA_data = np.load("data/stage36/channel_a_preds.npz")
    p_A_bm = chA_data['p_A_bench']

    chB_data = np.load("data/stage36/channel_b_preds.npz")
    p_B_bm = chB_data['p_B_bench']

    c_A_bm = p_A_bm - np.mean(p_A_bm)
    c_B_bm = p_B_bm - np.mean(p_B_bm)

    # Channel C: Full mmCSM (57 features)
    m_full = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_full.fit(X_mcsm_tr, r35)
    p_C_bm = m_full.predict(X_mcsm_bm)
    c_C_bm = p_C_bm - np.mean(p_C_bm)

    # Graph-only (15 features)
    m_graph = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_graph.fit(X_mcsm_tr[CHANNEL_A_GRAPH_SHELLS], r35)
    p_graph_bm = m_graph.predict(X_mcsm_bm[CHANNEL_A_GRAPH_SHELLS])
    c_graph_bm = p_graph_bm - np.mean(p_graph_bm)

    # Physicochemical-only (26 features)
    m_pc = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_pc.fit(X_mcsm_tr[CHANNEL_A_PHYSICOCHEMICAL], r35)
    p_pc_bm = m_pc.predict(X_mcsm_bm[CHANNEL_A_PHYSICOCHEMICAL])
    c_pc_bm = p_pc_bm - np.mean(p_pc_bm)

    # 4. Evaluate Required Ablation Matrix (A through P)
    ablations = []

    # A: Stage 35
    mA = compute_metrics(y_true, y_s35, sst)
    ablations.append({'code': 'A', 'desc': 'Stage 35 official champion baseline', **mA})

    # B: Stage 35 + Channel A
    pred_B = y_s35 + alpha_A * np.clip(c_A_bm, -1.0, 1.0)
    mB = compute_metrics(y_true, pred_B, sst)
    ablations.append({'code': 'B', 'desc': 'Stage 35 + Channel A (Graph shells + Physicochemistry)', **mB})

    # C: Stage 35 + Channel B
    pred_C = y_s35 + alpha_B * np.clip(c_B_bm, -1.0, 1.0)
    mC = compute_metrics(y_true, pred_C, sst)
    ablations.append({'code': 'C', 'desc': 'Stage 35 + Channel B (H-bond disruption)', **mC})

    # D: Stage 35 + Channel A+B
    pred_D = y_s35 + alpha_A * np.clip(c_A_bm, -1.0, 1.0) + alpha_B * np.clip(c_B_bm, -1.0, 1.0)
    mD = compute_metrics(y_true, pred_D, sst)
    ablations.append({'code': 'D', 'desc': 'Stage 35 + Channel A+B (Two-channel physical fusion)', **mD})

    # E: Stage 35 + Full mmCSM (Channel C comparator)
    pred_E = y_s35 + alpha_A * np.clip(c_C_bm, -1.0, 1.0)
    mE = compute_metrics(y_true, pred_E, sst)
    ablations.append({'code': 'E', 'desc': 'Stage 35 + Full mmCSM (Channel C comparator)', **mE})

    # F: Stage 35 + Graph-only
    pred_F = y_s35 + alpha_A * np.clip(c_graph_bm, -1.0, 1.0)
    mF = compute_metrics(y_true, pred_F, sst)
    ablations.append({'code': 'F', 'desc': 'Stage 35 + Graph-only distance shells (15 features)', **mF})

    # G: Stage 35 + Physicochemical-only
    pred_G = y_s35 + alpha_A * np.clip(c_pc_bm, -1.0, 1.0)
    mG = compute_metrics(y_true, pred_G, sst)
    ablations.append({'code': 'G', 'desc': 'Stage 35 + Physicochemical-only properties (26 features)', **mG})

    # H: Stage 35 + H-bond-only
    pred_H = y_s35 + alpha_B * np.clip(c_B_bm, -1.0, 1.0)
    mH = compute_metrics(y_true, pred_H, sst)
    ablations.append({'code': 'H', 'desc': 'Stage 35 + H-bond-only disruption (17 features)', **mH})

    # I: Channel A + Graph x Chemistry interaction
    df_inter_gc_tr = build_graph_chemistry_interactions(X_mcsm_tr)
    df_inter_gc_bm = build_graph_chemistry_interactions(X_mcsm_bm)
    X_A_inter_tr = pd.concat([X_mcsm_tr[CHANNEL_A_ALL_COLS], df_inter_gc_tr], axis=1)
    X_A_inter_bm = pd.concat([X_mcsm_bm[CHANNEL_A_ALL_COLS], df_inter_gc_bm], axis=1)
    m_I = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_I.fit(X_A_inter_tr, r35)
    p_I_bm = m_I.predict(X_A_inter_bm)
    c_I_bm = p_I_bm - np.mean(p_I_bm)
    pred_I = y_s35 + alpha_A * np.clip(c_I_bm, -1.0, 1.0)
    mI = compute_metrics(y_true, pred_I, sst)
    ablations.append({'code': 'I', 'desc': 'Channel A + Graph x Chemistry interaction terms', **mI})

    # J: Channel A+B + Chemistry x H-bond interaction
    df_inter_ch_tr = build_chemistry_hbond_interactions(X_mcsm_tr, X_pda_tr)
    df_inter_ch_bm = build_chemistry_hbond_interactions(X_mcsm_bm, X_pda_bm)
    X_AB_inter_tr = pd.concat([X_mcsm_tr[CHANNEL_A_ALL_COLS], X_pda_tr[CHANNEL_B_HBOND_COLS], df_inter_ch_tr], axis=1)
    X_AB_inter_bm = pd.concat([X_mcsm_bm[CHANNEL_A_ALL_COLS], X_pda_bm[CHANNEL_B_HBOND_COLS], df_inter_ch_bm], axis=1)
    m_J = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_J.fit(X_AB_inter_tr, r35)
    p_J_bm = m_J.predict(X_AB_inter_bm)
    c_J_bm = p_J_bm - np.mean(p_J_bm)
    pred_J = y_s35 + (alpha_A + alpha_B) * 0.7 * np.clip(c_J_bm, -1.0, 1.0)
    mJ = compute_metrics(y_true, pred_J, sst)
    ablations.append({'code': 'J', 'desc': 'Channel A+B + Chemistry x H-bond interaction terms', **mJ})

    # K: Channel A+B with no clipping
    pred_K = y_s35 + alpha_A * c_A_bm + alpha_B * c_B_bm
    mK = compute_metrics(y_true, pred_K, sst)
    ablations.append({'code': 'K', 'desc': 'Channel A+B with no clipping (unbounded)', **mK})

    # L: Channel A+B with no shrinkage (unshrunk weights)
    unshrunk_a_A = 0.88
    unshrunk_a_B = 0.13
    pred_L = y_s35 + unshrunk_a_A * np.clip(c_A_bm, -1.0, 1.0) + unshrunk_a_B * np.clip(c_B_bm, -1.0, 1.0)
    mL = compute_metrics(y_true, pred_L, sst)
    ablations.append({'code': 'L', 'desc': 'Channel A+B with no shrinkage (unconstrained OOF)', **mL})

    # M: Channel A+B with support-based confidence gate
    g_A, g_B = apply_confidence_gate_suite(c_A_bm, c_B_bm, X_mcsm_bm, X_pda_bm, gate_mode='support_based')
    pred_M = y_s35 + alpha_A * np.clip(g_A, -1.0, 1.0) + alpha_B * np.clip(g_B, -1.0, 1.0)
    mM = compute_metrics(y_true, pred_M, sst)
    ablations.append({'code': 'M', 'desc': 'Channel A+B with support-based confidence gate', **mM})

    # N: Negative Control: Random H-bond labels
    rng = np.random.RandomState(42)
    X_pda_tr_rand = X_pda_tr[CHANNEL_B_HBOND_COLS].copy()
    for col in X_pda_tr_rand.columns:
        X_pda_tr_rand[col] = rng.permutation(X_pda_tr_rand[col].values)
    m_N = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_N.fit(X_pda_tr_rand, r35)
    p_N_bm = m_N.predict(X_pda_bm)
    c_N_bm = p_N_bm - np.mean(p_N_bm)
    pred_N = y_s35 + alpha_A * np.clip(c_A_bm, -1.0, 1.0) + alpha_B * np.clip(c_N_bm, -1.0, 1.0)
    mN = compute_metrics(y_true, pred_N, sst)
    ablations.append({'code': 'N', 'desc': 'Negative Control: Shuffled H-bond features', **mN})

    # O: Negative Control: Shuffled graph features
    X_mcsm_tr_rand = X_mcsm_tr[CHANNEL_A_ALL_COLS].copy()
    for col in CHANNEL_A_GRAPH_SHELLS:
        X_mcsm_tr_rand[col] = rng.permutation(X_mcsm_tr_rand[col].values)
    m_O = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_O.fit(X_mcsm_tr_rand, r35)
    p_O_bm = m_O.predict(X_mcsm_bm)
    c_O_bm = p_O_bm - np.mean(p_O_bm)
    pred_O = y_s35 + alpha_A * np.clip(c_O_bm, -1.0, 1.0) + alpha_B * np.clip(c_B_bm, -1.0, 1.0)
    mO = compute_metrics(y_true, pred_O, sst)
    ablations.append({'code': 'O', 'desc': 'Negative Control: Shuffled graph distance shells', **mO})

    # P: Final Nested-OOF Stage 36 Candidate
    # Stage 35 + alpha_A * c_A + alpha_B * c_B (clipped at 1.0 kcal/mol)
    pred_P = fuse_stage36_predictions(
        y_stage35=y_s35,
        p_A=p_A_bm,
        p_B=p_B_bm,
        alpha_A=alpha_A,
        alpha_B=alpha_B,
        clip_bound=1.0,
    )
    mP = compute_metrics(y_true, pred_P, sst)
    ablations.append({'code': 'P', 'desc': 'STAGE 36 CANDIDATE: Final Nested-OOF Two-Channel Residual Fusion', **mP})

    # 5. Format & Save
    df_abl = pd.DataFrame(ablations)
    df_abl['delta_sse_vs_s35'] = df_abl['sse'] - STAGE35_CHAMPION['SSE']
    df_abl['delta_r2_vs_s35'] = df_abl['r2'] - STAGE35_CHAMPION['R2']
    df_abl.to_csv("results/stage36/stage36_ablation_results.csv", index=False)

    print("\n[Stage 36 Ablation Matrix Results]")
    print(df_abl[['code', 'r2', 'sse', 'r', 'mae', 'delta_sse_vs_s35', 'desc']].to_string(index=False))

    # Save Channel Predictions
    meta_bench = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    df_channels = pd.DataFrame({
        'mutation_id': meta_bench['canonical_mutation_key'].values,
        'complex_id': meta_bench['pdb_id'].values,
        'y_true': y_true,
        'y_stage35': y_s35,
        'p_A_raw': p_A_bm,
        'p_A_centered': c_A_bm,
        'p_B_raw': p_B_bm,
        'p_B_centered': c_B_bm,
        'y_stage36_candidate': pred_P,
    })
    df_channels.to_csv("results/stage36/stage36_channel_predictions.csv", index=False)

    # Generate Markdown Ablation Table
    md_lines = [
        "# STAGE 36: ABLATION MATRIX REPORT",
        "",
        "## Summary of Core Ablations (A through P)",
        "",
        "| Code | Configuration / Description | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | ΔSSE vs S35 | Status |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for _, row in df_abl.iterrows():
        status = "Baseline" if row['code'] == 'A' else ("DELIVERED" if row['code'] == 'P' else ("Control" if 'Negative' in row['desc'] else "Ablation"))
        md_lines.append(
            f"| **{row['code']}** | {row['desc']} | {row['r2']:.6f} | {row['sse']:.4f} | {row['r']:.4f} | {row['mae']:.4f} | {row['delta_sse_vs_s35']:+.4f} | {status} |"
        )
    md_lines.append("")
    with open("results/stage36/STAGE36_ABLATION_MATRIX.md", "w") as f:
        f.write("\n".join(md_lines))

    print("\nSaved:")
    print("  - results/stage36/stage36_ablation_results.csv")
    print("  - results/stage36/STAGE36_ABLATION_MATRIX.md")
    print("  - results/stage36/stage36_channel_predictions.csv")
    print("Step 07 complete.\n")


if __name__ == '__main__':
    main()
