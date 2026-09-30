"""
Stage 4 - Step 13: Truly Independent External Test Set Evaluation & Error Analysis
================================================================================
Evaluates the locked final model and component candidates on the truly independent
external test set (N=112 experimental mutations across 35 PDB complexes, 0 overlap):
- Dual evaluation alongside the frozen benchmark
- Bootstrap 95% confidence intervals (1,000 resamples)
- Stratified error analysis (alanine scanning, charge changes, sequence identity)
- Residual analysis and scatter export

Saves:
- results/stage4/independent_test_scorecard.csv
- results/stage4/independent_test_predictions.csv
- results/stage4/independent_test_error_analysis.csv
"""

import os
import sys
import json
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
    print("STAGE 4 - STEP 13: INDEPENDENT EXTERNAL TEST SET EVALUATION")
    print("=" * 75)

    out_dir = "results/stage4"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load independent test dataset and extracted features
    df_test = pd.read_csv("data/stage4_external_test/independent_test_set.csv")
    test_feats = np.load("data/stage4_external_test/independent_test_features.npz")

    y_test = test_feats['y']
    X_esm = test_feats['esm_feats']
    X_phys = test_feats['phys_feats']

    print(f"Loaded Independent External Test Set: N = {len(y_test)} mutations across {df_test['pdb_id'].nunique()} PDBs")
    print(f"Target distribution: Mean = {np.mean(y_test):.3f}, Std = {np.std(y_test):.3f}, Range = [{np.min(y_test):.2f}, {np.max(y_test):.2f}]")

    # Format feature matrices
    X_c1 = X_phys.copy()
    X_c2 = np.hstack([X_esm, X_phys])
    X_c3 = X_c2.copy()

    df_test_inv = pd.DataFrame({
        'wild_type': df_test['wild_type'].values,
        'mutant': df_test['mutant'].values
    })
    X_inv = build_mutation_invariant_features(df_test_inv)
    X_c4 = np.hstack([X_inv, X_esm[:, 640:1280]])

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

    # 3. Generate predictions
    p_c1 = m_c1.predict(sc_c1.transform(X_c1))
    p_c2 = m_c2.predict(sc_c2.transform(X_c2))

    with torch.no_grad():
        X_c3_t = torch.tensor(sc_c3.transform(X_c3), dtype=torch.float32)
        p_c3 = m_c3(X_c3_t).numpy()

    p_c4 = m_c4.predict(sc_c4.transform(X_c4))

    # Ensembles
    p_ens_equal = (p_c1 + p_c2 + p_c3 + p_c4) / 4.0

    w_nnls = np.array([
        weights_info['nnls_weights']['C1_Physics_XGB'],
        weights_info['nnls_weights']['C2_ESM_Phys_XGB'],
        weights_info['nnls_weights']['C3_ESM_Phys_MLP'],
        weights_info['nnls_weights']['C4_Invariant_ESM_XGB']
    ])
    p_ens_nnls = np.column_stack([p_c1, p_c2, p_c3, p_c4]) @ w_nnls

    # 4. Scorecard
    models_eval = {
        "C1 (Physics-Only XGBoost)": p_c1,
        "C2 (Corrected ESM + Physics XGBoost)": p_c2,
        "C3 (Corrected ESM + Physics MLP)": p_c3,
        "C4 (Mutation-Centric Invariant XGBoost)": p_c4,
        "C5b (Ensemble: Nested NNLS Stacking)": p_ens_nnls,
        "C5a (LOCKED FINAL MODEL: Equal Ensemble C1-C4)": p_ens_equal
    }

    scorecard_rows = []
    print("\n" + "=" * 80)
    print(f"{'Model / Architecture':48s} | {'r (95% CI)':20s} | {'rho':6s} | {'R2':6s} | {'MAE':6s}")
    print("=" * 80)

    for name, p in models_eval.items():
        m = compute_metrics(y_test, p)
        ci = bootstrap_ci(y_test, p, n_boot=1000)

        status = "locked_final" if "LOCKED FINAL MODEL" in name else "stage4_candidate"

        scorecard_rows.append({
            "Model": name,
            "Evaluation_Status": status,
            "Dataset": "Truly Independent External Test Set (N=112)",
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
    score_csv = os.path.join(out_dir, "independent_test_scorecard.csv")
    df_score.to_csv(score_csv, index=False)
    print(f"\n[SAVED] Independent test scorecard saved to: {score_csv}")

    # 5. Stratified Error Analysis
    print("\n" + "=" * 75)
    print("STRATIFIED SUBGROUP ERROR ANALYSIS (LOCKED FINAL MODEL):")
    print("=" * 75)

    is_ala_scan = (df_test['mutant'] == 'A').values
    is_non_ala = ~is_ala_scan
    
    # Charge change
    from src.preprocessing.feature_extraction import CHARGE_SCALE
    charge_change = np.array([CHARGE_SCALE.get(m, 0.0) != CHARGE_SCALE.get(w, 0.0) for w, m in zip(df_test['wild_type'], df_test['mutant'])])

    # Destabilizing vs Neutral/Stabilizing
    is_destab = (y_test < -0.5)
    is_neutral_stab = (y_test >= -0.5)

    strat_groups = [
        ("Alanine Scanning Mutations (X -> A)", is_ala_scan),
        ("Non-Alanine Substitutions", is_non_ala),
        ("Charge-Altering Substitutions", charge_change),
        ("Charge-Preserving Substitutions", ~charge_change),
        ("Strongly Destabilizing (ddG < -0.5)", is_destab),
        ("Moderate / Neutral / Stabilizing (ddG >= -0.5)", is_neutral_stab),
        ("All Independent Test Mutations", np.ones(len(y_test), dtype=bool))
    ]

    strat_rows = []
    for s_name, mask in strat_groups:
        n_sub = int(np.sum(mask))
        if n_sub < 5:
            continue
        y_s = y_test[mask]
        p_s = p_ens_equal[mask]
        m_s = compute_metrics(y_s, p_s)

        print(f"  {s_name:45s} (N={n_sub:3d}) | r = {m_s['Pearson_r']:.4f} | rho = {m_s['Spearman_rho']:.4f} | MAE = {m_s['MAE']:.4f}")
        strat_rows.append({
            "Subgroup": s_name,
            "N": n_sub,
            "Fraction": round(n_sub / len(y_test), 4),
            "Pearson_r": m_s['Pearson_r'],
            "Spearman_rho": m_s['Spearman_rho'],
            "R2": m_s['R2'],
            "MAE": m_s['MAE'],
            "RMSE": m_s['RMSE']
        })

    df_strat = pd.DataFrame(strat_rows)
    strat_csv = os.path.join(out_dir, "independent_test_error_analysis.csv")
    df_strat.to_csv(strat_csv, index=False)
    print(f"\n[SAVED] Stratified error analysis saved to: {strat_csv}")

    # 6. Save Predictions CSV
    df_test_preds = df_test[['pdb_id', 'protein_chain', 'residue_position', 'wild_type', 'mutant', 'canon_key', 'experimental_ddg_normalized', 'literature_id']].copy()
    df_test_preds['pred_C1'] = np.round(p_c1, 4)
    df_test_preds['pred_C2'] = np.round(p_c2, 4)
    df_test_preds['pred_C3'] = np.round(p_c3, 4)
    df_test_preds['pred_C4'] = np.round(p_c4, 4)
    df_test_preds['pred_Locked_Equal_Ensemble'] = np.round(p_ens_equal, 4)
    df_test_preds['pred_NNLS_Ensemble'] = np.round(p_ens_nnls, 4)
    df_test_preds['residual_Locked_Ensemble'] = np.round(df_test_preds['experimental_ddg_normalized'] - p_ens_equal, 4)

    test_preds_csv = os.path.join(out_dir, "independent_test_predictions.csv")
    df_test_preds.to_csv(test_preds_csv, index=False)
    print(f"[SAVED] Independent test predictions saved to: {test_preds_csv}")

if __name__ == "__main__":
    main()
