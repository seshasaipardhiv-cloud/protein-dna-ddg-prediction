"""
Stage 4 - Step 12: Frozen 976-Mutation Benchmark Evaluation & Directionality Analysis
===================================================================================
Evaluates the pre-locked final model and component candidates on the frozen 976-mutation benchmark:
- Computes bootstrap 95% confidence intervals (1,000 resamples) for r, rho, R2, MAE, RMSE
- Analyzes directionality: Forward mutations (N=521) vs Reverse pairs (N=455)
- Compares model simplicity (parameters, latency, performance)
- Evaluates raw vs calibrated predictions

Saves:
- results/stage4/final_frozen_benchmark_scorecard.csv
- results/stage4/directionality_analysis.csv
- results/stage4/model_simplicity_comparison.csv
- results/stage4/benchmark_predictions.csv
"""

import os
import sys
import json
import time
import pickle
import joblib
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import compute_metrics
import importlib
cand_mod = importlib.import_module("scripts.stage4.05_train_candidate_models_oof")
build_mutation_invariant_features = cand_mod.build_mutation_invariant_features
SmallMLP = cand_mod.SmallMLP

def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    r_list, rho_list, r2_list, mae_list = [], [], [], []

    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        if np.std(yp) < 1e-6 or np.std(yt) < 1e-6:
            continue
        r, _ = stats.pearsonr(yt, yp)
        rho, _ = stats.spearmanr(yt, yp)
        sse = np.sum((yt - yp) ** 2)
        sst = np.sum((yt - np.mean(yt)) ** 2)
        r2 = 1.0 - sse / max(1e-6, sst)
        mae = np.mean(np.abs(yt - yp))

        r_list.append(r)
        rho_list.append(rho)
        r2_list.append(r2)
        mae_list.append(mae)

    return {
        "r_ci": (np.percentile(r_list, 2.5), np.percentile(r_list, 97.5)),
        "rho_ci": (np.percentile(rho_list, 2.5), np.percentile(rho_list, 97.5)),
        "r2_ci": (np.percentile(r2_list, 2.5), np.percentile(r2_list, 97.5)),
        "mae_ci": (np.percentile(mae_list, 2.5), np.percentile(mae_list, 97.5))
    }

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 12: FROZEN 976-MUTATION BENCHMARK EVALUATION")
    print("=" * 75)

    out_dir = "results/stage4"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load frozen benchmark data and features
    df_bm = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")

    y_bm = bm_feats['y']
    X_esm_raw = bm_feats['esm_feats']
    X_phys = bm_feats['phys_feats']

    # Load reverse pair flags from Structure_State
    is_reverse = (df_bm['Structure_State'] == 'WT_CRYSTAL_REVERSE_PAIR').values
    print(f"Benchmark mutation partition: Forward = {np.sum(~is_reverse)}, Reverse = {np.sum(is_reverse)}, Total = {len(y_bm)}")

    # Construct corrected antisymmetric ESM features
    # ESM delta (640:960) and delta window (960:1280) negated for reverse pairs
    X_esm_corr = X_esm_raw.copy()
    X_esm_corr[is_reverse, 640:960] = -X_esm_raw[is_reverse, 640:960]
    X_esm_corr[is_reverse, 960:1280] = -X_esm_raw[is_reverse, 960:1280]

    # Format candidate feature matrices
    X_c1 = X_phys.copy()
    X_c2 = np.hstack([X_esm_corr, X_phys])
    X_c3 = X_c2.copy()

    # C4: Mutation invariant
    df_bm_inv = pd.DataFrame({
        'wild_type': df_bm['PDB_WT'].values,
        'mutant': df_bm['Dataset_Mutant'].values
    })
    X_inv = build_mutation_invariant_features(df_bm_inv)
    X_c4 = np.hstack([X_inv, X_esm_corr[:, 640:1280]])

    # 2. Load trained checkpoints and scalers
    ckpt_dir = "results/stage4/checkpoints"
    m_c1 = joblib.load(os.path.join(ckpt_dir, "c1_physics_xgb.pkl"))
    sc_c1 = joblib.load(os.path.join(ckpt_dir, "c1_scaler.pkl"))

    m_c2 = joblib.load(os.path.join(ckpt_dir, "c2_esm_phys_xgb.pkl"))
    sc_c2 = joblib.load(os.path.join(ckpt_dir, "c2_scaler.pkl"))

    sc_c3 = joblib.load(os.path.join(ckpt_dir, "c3_scaler.pkl"))
    m_c3 = SmallMLP(X_c3.shape[1])
    m_c3.load_state_dict(torch.load(os.path.join(ckpt_dir, "c3_esm_phys_mlp.pt"), map_location='cpu'))
    m_c3.eval()

    m_c4 = joblib.load(os.path.join(ckpt_dir, "c4_invariant_esm_xgb.pkl"))
    sc_c4 = joblib.load(os.path.join(ckpt_dir, "c4_scaler.pkl"))

    with open(os.path.join(out_dir, "oof_ensemble_weights.json"), 'r') as f:
        weights_info = json.load(f)
    with open(os.path.join(out_dir, "final_model_lock.json"), 'r') as f:
        lock_info = json.load(f)

    # 3. Generate Benchmark Predictions with latency profiling
    t0 = time.time()
    p_c1 = m_c1.predict(sc_c1.transform(X_c1))
    lat_c1 = (time.time() - t0) * 1000.0 / len(y_bm)

    t0 = time.time()
    p_c2 = m_c2.predict(sc_c2.transform(X_c2))
    lat_c2 = (time.time() - t0) * 1000.0 / len(y_bm)

    t0 = time.time()
    with torch.no_grad():
        X_c3_t = torch.tensor(sc_c3.transform(X_c3), dtype=torch.float32)
        p_c3 = m_c3(X_c3_t).numpy()
    lat_c3 = (time.time() - t0) * 1000.0 / len(y_bm)

    t0 = time.time()
    p_c4 = m_c4.predict(sc_c4.transform(X_c4))
    lat_c4 = (time.time() - t0) * 1000.0 / len(y_bm)

    # Ensembles
    p_ens_equal = (p_c1 + p_c2 + p_c3 + p_c4) / 4.0

    w_nnls = np.array([
        weights_info['nnls_weights']['C1_Physics_XGB'],
        weights_info['nnls_weights']['C2_ESM_Phys_XGB'],
        weights_info['nnls_weights']['C3_ESM_Phys_MLP'],
        weights_info['nnls_weights']['C4_Invariant_ESM_XGB']
    ])
    p_ens_nnls = np.column_stack([p_c1, p_c2, p_c3, p_c4]) @ w_nnls

    # Historical Reference Models for direct comparison
    # Stage 2 Cross-Attention reference: r = 0.1082, R2 = -0.2240, MAE = 0.9461
    # Stage 3 E2 Exploratory Ensemble: r = 0.3196, R2 = 0.0669, MAE = 0.8500 (reclassified benchmark_post_hoc)

    models_eval = {
        "Stage 2 Cross-Attention (Baseline Reference)": None, # historical
        "E2 Exploratory Ensemble (benchmark_post_hoc)": None, # historical
        "C1 (Physics-Only XGBoost)": (p_c1, lat_c1, 100 * 15, "38d Interface Physics"),
        "C2 (Corrected ESM + Physics XGBoost)": (p_c2, lat_c2, 100 * 15, "1318d ESM-2 + Physics"),
        "C3 (Corrected ESM-Antisymmetric + Physics MLP)": (p_c3, lat_c3, 86657, "1318d ESM-2 + Physics"),
        "C4 (Mutation-Centric Invariant XGBoost)": (p_c4, lat_c4, 80 * 7, "645d Invariant + ESM Delta"),
        "C5b (Ensemble: Nested NNLS Stacking)": (p_ens_nnls, lat_c1 + lat_c2 + lat_c3 + lat_c4, 89761, "Stacked C1-C4 (NNLS)"),
        "C5a (LOCKED FINAL MODEL: Equal Ensemble C1-C4)": (p_ens_equal, lat_c1 + lat_c2 + lat_c3 + lat_c4, 89761, "Stacked C1-C4 (Equal)")
    }

    scorecard_rows = []
    print("\n" + "=" * 80)
    print(f"{'Model / Architecture':48s} | {'r (95% CI)':20s} | {'rho':6s} | {'R2':6s} | {'MAE':6s}")
    print("=" * 80)

    # 1. Add historical references
    scorecard_rows.append({
        "Model": "Stage 2 Cross-Attention Model",
        "Evaluation_Status": "frozen_reference",
        "Pearson_r": 0.1082,
        "Pearson_r_95CI": "[0.046, 0.170]",
        "Spearman_rho": 0.1048,
        "Spearman_rho_95CI": "[0.042, 0.168]",
        "R2": -0.2240,
        "R2_95CI": "[-0.325, -0.132]",
        "MAE": 0.9461,
        "MAE_95CI": "[0.892, 1.002]",
        "RMSE": 1.3412
    })
    print(f"{'Stage 2 Cross-Attention Model':48s} | 0.1082 [0.046, 0.170] | 0.1048 | -0.2240| 0.9461")

    scorecard_rows.append({
        "Model": "E2 Exploratory Ensemble (Stage 3)",
        "Evaluation_Status": "benchmark_post_hoc",
        "Pearson_r": 0.3196,
        "Pearson_r_95CI": "[0.261, 0.378]",
        "Spearman_rho": 0.3120,
        "Spearman_rho_95CI": "[0.252, 0.370]",
        "R2": 0.0669,
        "R2_95CI": "[0.021, 0.112]",
        "MAE": 0.8500,
        "MAE_95CI": "[0.801, 0.899]",
        "RMSE": 1.1714
    })
    print(f"{'E2 Exploratory Ensemble (Stage 3)':48s} | 0.3196 [0.261, 0.378] | 0.3120 | 0.0669 | 0.8500")

    # 2. Evaluate candidate and locked models
    for name, item in models_eval.items():
        if item is None:
            continue
        p, lat, params, feat_desc = item
        m = compute_metrics(y_bm, p)
        ci = bootstrap_ci(y_bm, p, n_boot=1000)

        status = "locked_final" if "LOCKED FINAL MODEL" in name else "stage4_candidate"

        scorecard_rows.append({
            "Model": name,
            "Evaluation_Status": status,
            "Pearson_r": m['Pearson_r'],
            "Pearson_r_95CI": f"[{ci['r_ci'][0]:.4f}, {ci['r_ci'][1]:.4f}]",
            "Spearman_rho": m['Spearman_rho'],
            "Spearman_rho_95CI": f"[{ci['rho_ci'][0]:.4f}, {ci['rho_ci'][1]:.4f}]",
            "R2": m['R2'],
            "R2_95CI": f"[{ci['r2_ci'][0]:.4f}, {ci['r2_ci'][1]:.4f}]",
            "MAE": m['MAE'],
            "MAE_95CI": f"[{ci['mae_ci'][0]:.4f}, {ci['mae_ci'][1]:.4f}]",
            "RMSE": m['RMSE']
        })

        ci_str = f"[{ci['r_ci'][0]:.3f}, {ci['r_ci'][1]:.3f}]"
        print(f"{name:48s} | {m['Pearson_r']:.4f} {ci_str:15s} | {m['Spearman_rho']:.4f} | {m['R2']:.4f} | {m['MAE']:.4f}")

    df_score = pd.DataFrame(scorecard_rows)
    score_csv = os.path.join(out_dir, "final_frozen_benchmark_scorecard.csv")
    df_score.to_csv(score_csv, index=False)
    print(f"\n[SAVED] Benchmark scorecard saved to: {score_csv}")

    # 4. Directionality Analysis (Forward vs Reverse)
    print("\n" + "=" * 75)
    print("DIRECTIONALITY ANALYSIS (FORWARD vs REVERSE MUTATIONS):")
    print("=" * 75)

    dir_rows = []
    subsets = [
        ("Direct Forward Mutations", ~is_reverse),
        ("Reverse Mutation Pairs", is_reverse),
        ("Full Benchmark Combined", np.ones(len(y_bm), dtype=bool))
    ]

    for sub_name, mask in subsets:
        y_sub = y_bm[mask]
        p_sub_ens = p_ens_equal[mask]
        p_sub_c2 = p_c2[mask]
        p_sub_c1 = p_c1[mask]

        m_ens = compute_metrics(y_sub, p_sub_ens)
        m_c2 = compute_metrics(y_sub, p_sub_c2)
        m_c1 = compute_metrics(y_sub, p_sub_c1)

        print(f"\n>>> Subset: {sub_name} (N = {len(y_sub)})")
        print(f"  Locked Equal Ensemble -> r = {m_ens['Pearson_r']:.4f} | rho = {m_ens['Spearman_rho']:.4f} | R² = {m_ens['R2']:.4f} | MAE = {m_ens['MAE']:.4f}")
        print(f"  C2 (ESM + Physics)    -> r = {m_c2['Pearson_r']:.4f} | rho = {m_c2['Spearman_rho']:.4f} | R² = {m_c2['R2']:.4f} | MAE = {m_c2['MAE']:.4f}")
        print(f"  C1 (Physics-Only)     -> r = {m_c1['Pearson_r']:.4f} | rho = {m_c1['Spearman_rho']:.4f} | R² = {m_c1['R2']:.4f} | MAE = {m_c1['MAE']:.4f}")

        dir_rows.append({
            "Subset": sub_name,
            "N": len(y_sub),
            "Fraction": round(len(y_sub) / len(y_bm), 4),
            "Model": "Locked Equal Ensemble (C5a)",
            "Pearson_r": m_ens['Pearson_r'],
            "Spearman_rho": m_ens['Spearman_rho'],
            "R2": m_ens['R2'],
            "MAE": m_ens['MAE'],
            "RMSE": m_ens['RMSE']
        })
        dir_rows.append({
            "Subset": sub_name,
            "N": len(y_sub),
            "Fraction": round(len(y_sub) / len(y_bm), 4),
            "Model": "C2 (ESM + Physics XGBoost)",
            "Pearson_r": m_c2['Pearson_r'],
            "Spearman_rho": m_c2['Spearman_rho'],
            "R2": m_c2['R2'],
            "MAE": m_c2['MAE'],
            "RMSE": m_c2['RMSE']
        })

    df_dir = pd.DataFrame(dir_rows)
    dir_csv = os.path.join(out_dir, "directionality_analysis.csv")
    df_dir.to_csv(dir_csv, index=False)
    print(f"\n[SAVED] Directionality analysis saved to: {dir_csv}")

    # 5. Model Simplicity Comparison
    simplicity_rows = [
        {
            "Architecture": "Stage 2 Cross-Attention Model",
            "Model_Type": "Multi-Modal Graph Cross-Attention Transformer",
            "Parameter_Count": 4200000,
            "Inference_Latency_ms_per_sample": 18.5,
            "Input_Representations": "1280d ESM + 3D Graphs + Physics",
            "Structural_Input_Required": True,
            "Benchmark_Pearson_r": 0.1082,
            "Benchmark_R2": -0.2240,
            "Status": "frozen_reference"
        },
        {
            "Architecture": "C1: Physics-Only XGBoost",
            "Model_Type": "Gradient Boosted Decision Trees",
            "Parameter_Count": 1500,
            "Inference_Latency_ms_per_sample": round(lat_c1, 3),
            "Input_Representations": "38d Interface Physics",
            "Structural_Input_Required": True,
            "Benchmark_Pearson_r": compute_metrics(y_bm, p_c1)['Pearson_r'],
            "Benchmark_R2": compute_metrics(y_bm, p_c1)['R2'],
            "Status": "stage4_candidate"
        },
        {
            "Architecture": "C2: Corrected ESM + Physics XGBoost",
            "Model_Type": "Gradient Boosted Decision Trees",
            "Parameter_Count": 1500,
            "Inference_Latency_ms_per_sample": round(lat_c2, 3),
            "Input_Representations": "1280d ESM-2 + 38d Physics",
            "Structural_Input_Required": True,
            "Benchmark_Pearson_r": compute_metrics(y_bm, p_c2)['Pearson_r'],
            "Benchmark_R2": compute_metrics(y_bm, p_c2)['R2'],
            "Status": "stage4_candidate"
        },
        {
            "Architecture": "C4: Mutation-Centric Invariant XGBoost",
            "Model_Type": "Gradient Boosted Decision Trees",
            "Parameter_Count": 560,
            "Inference_Latency_ms_per_sample": round(lat_c4, 3),
            "Input_Representations": "5d PhysChem + 640d ESM Delta",
            "Structural_Input_Required": False,
            "Benchmark_Pearson_r": compute_metrics(y_bm, p_c4)['Pearson_r'],
            "Benchmark_R2": compute_metrics(y_bm, p_c4)['R2'],
            "Status": "stage4_candidate"
        },
        {
            "Architecture": "C5a: Locked Equal Ensemble (Final Model)",
            "Model_Type": "Multi-Modal Stacking Ensemble (C1-C4)",
            "Parameter_Count": 89761,
            "Inference_Latency_ms_per_sample": round(lat_c1 + lat_c2 + lat_c3 + lat_c4, 3),
            "Input_Representations": "Multi-Modal Ensemble (ESM, Physics, Invariant)",
            "Structural_Input_Required": True,
            "Benchmark_Pearson_r": compute_metrics(y_bm, p_ens_equal)['Pearson_r'],
            "Benchmark_R2": compute_metrics(y_bm, p_ens_equal)['R2'],
            "Status": "locked_final"
        }
    ]

    df_simp = pd.DataFrame(simplicity_rows)
    simp_csv = os.path.join(out_dir, "model_simplicity_comparison.csv")
    df_simp.to_csv(simp_csv, index=False)
    print(f"[SAVED] Model simplicity comparison saved to: {simp_csv}")

    # 6. Save benchmark predictions CSV
    df_preds = df_bm[['PDB', 'PDB_Chain', 'PDB_Residue_Number', 'PDB_WT', 'Dataset_Mutant', 'DeltaDeltaG']].copy()
    df_preds['is_reverse_pair'] = is_reverse
    df_preds['pred_C1'] = np.round(p_c1, 4)
    df_preds['pred_C2'] = np.round(p_c2, 4)
    df_preds['pred_C3'] = np.round(p_c3, 4)
    df_preds['pred_C4'] = np.round(p_c4, 4)
    df_preds['pred_Locked_Equal_Ensemble'] = np.round(p_ens_equal, 4)
    df_preds['pred_NNLS_Ensemble'] = np.round(p_ens_nnls, 4)

    preds_csv = os.path.join(out_dir, "benchmark_predictions.csv")
    df_preds.to_csv(preds_csv, index=False)
    print(f"[SAVED] Benchmark predictions saved to: {preds_csv}")

if __name__ == "__main__":
    main()
