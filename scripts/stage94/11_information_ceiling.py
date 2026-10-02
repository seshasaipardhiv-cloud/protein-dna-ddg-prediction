"""
Stage 94 - Script 11: Information Ceiling Battery (A through H)
Author: Antigravity AI
Date: October 2026

Evaluates the 8 mandatory information ceilings in exact order:
Ceiling A: Stage 76 only
Ceiling B: Mechanism features only (direct ΔΔG from mechanisms)
Ceiling C: Stage 93 mechanism residual model only (residual from mechanisms)
Ceiling D: Stage 76 + Stage 93 correction (Stage 93 champion)
Ceiling E: Stage 76 + mechanism-conditioned amplitude (Model C without deferral)
Ceiling F: Stage 76 + amplitude + selective defer
Ceiling G: Stage 76 + amplitude + tail specialist (without deferral)
Ceiling H: Full Stage 94 (Stage 76 + amplitude + tail specialist + selective defer)

Outputs:
results/stage94/STAGE94_INFORMATION_CEILING.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 11: INFORMATION CEILING BATTERY (A - H)")
    print("=" * 80)
    
    # Load required data
    s94_oof = pd.read_csv("results/stage94/STAGE94_OOF_PREDICTIONS.csv")
    s93_oof = pd.read_csv("results/stage93/STAGE93_OOF_PREDICTIONS.csv")
    amp_oof = pd.read_parquet("results/stage94/stage94_amplitude_oof.parquet")
    tail_oof = pd.read_parquet("results/stage94/stage94_tail_oof.parquet")
    df_feat = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    df_folds = pd.read_csv("results/stage94/stage94_cv_folds.csv")
    
    y_true = s94_oof["y_true"].values
    y_s76 = s94_oof["y_stage76"].values
    cv_fold = df_folds["cv_fold"].values
    
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    s76_sse = np.sum((y_true - y_s76) ** 2)
    
    # Feature columns for Ceiling B
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76", "cv_fold"
    ]
    feat_cols = [c for c in df_feat.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_feat[c])]
    
    # Ceiling B: Mechanism features only (predicting y_true directly without Stage 76)
    oof_b = np.zeros(len(df_feat))
    for f in range(5):
        tr_idx = np.where(cv_fold != f)[0]
        val_idx = np.where(cv_fold == f)[0]
        
        reg_b = HistGradientBoostingRegressor(
            max_depth=3, min_samples_leaf=35, l2_regularization=10.0,
            learning_rate=0.03, max_iter=60, random_state=42 + f
        )
        reg_b.fit(df_feat.iloc[tr_idx][feat_cols].values, y_true[tr_idx])
        oof_b[val_idx] = reg_b.predict(df_feat.iloc[val_idx][feat_cols].values)
        
    # Ceiling C: Stage 93 residual prediction alone (predicting y = mean(y) + e_hat)
    s93_e_hat = s93_oof["Model_C_HGB_e_hat"].values
    oof_c = np.mean(y_true) + s93_e_hat
    
    # Ceiling D: Stage 76 + Stage 93 correction
    oof_d = s93_oof["Model_C_HGB"].values
    
    # Ceiling E: Stage 76 + mechanism-conditioned amplitude (Model C without deferral)
    oof_e = y_s76 + amp_oof["c_Model_C"].values
    
    # Ceiling F: Stage 76 + amplitude + selective defer (base model deferred)
    c_base = amp_oof["c_Model_C"].values
    exp_u_base = s94_oof["expected_u_base"].values
    c_f = np.where(exp_u_base > 0.0, c_base, 0.0)
    oof_f = y_s76 + c_f
    
    # Ceiling G: Stage 76 + amplitude + tail specialist (combined without deferral)
    tail_prob = tail_oof["tail_prob"].values
    c_tail = tail_oof["tail_correction"].values
    c_g = np.where(tail_prob > 0.5, c_tail, c_base)
    oof_g = y_s76 + c_g
    
    # Ceiling H: Full Stage 94 (Stage 76 + amplitude + tail + selective defer)
    oof_h = s94_oof["y_stage94"].values
    
    ceilings = [
        ("Ceiling A", "Stage 76 Only", y_s76),
        ("Ceiling B", "Mechanism Features Only", oof_b),
        ("Ceiling C", "Stage 93 Mechanism Residual Model Only", oof_c),
        ("Ceiling D", "Stage 76 + Stage 93 Correction", oof_d),
        ("Ceiling E", "Stage 76 + Mechanism-Conditioned Amplitude", oof_e),
        ("Ceiling F", "Stage 76 + Amplitude + Selective Defer", oof_f),
        ("Ceiling G", "Stage 76 + Amplitude + Tail Specialist", oof_g),
        ("Ceiling H", "Full Stage 94 (Complete System)", oof_h)
    ]
    
    rows = []
    for code, name, preds in ceilings:
        res = y_true - preds
        sse = float(np.sum(res ** 2))
        r2 = float(1.0 - sse / sst)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r = float(np.corrcoef(y_true, preds)[0, 1])
        d_sse = sse - s76_sse
        d_r2 = r2 - (1.0 - s76_sse / sst)
        
        rows.append({
            "Ceiling": code,
            "Description": name,
            "SSE": round(sse, 4),
            "R2": round(r2, 6),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "Pearson_r": round(r, 4),
            "Delta_SSE_vs_S76": round(d_sse, 4),
            "Delta_R2_vs_S76": round(d_r2, 6)
        })
        
    df_ceil = pd.DataFrame(rows)
    df_ceil.to_csv("results/stage94/STAGE94_INFORMATION_CEILING.csv", index=False)
    print("\nInformation Ceiling Results:")
    print(df_ceil.to_string(index=False))
    print("\nSaved results/stage94/STAGE94_INFORMATION_CEILING.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
