"""
Stage 94 - Script 12: Mandatory Negative Controls (Controls 1 - 7)
Author: Antigravity AI
Date: October 2026

Evaluates 7 negative controls:
Control 1: Shuffled mechanism labels
Control 2: Wrong-complex mechanism features
Control 3: Shuffled Stage 76 predictions
Control 4: Sign shuffle
Control 5: Amplitude shuffle
Control 6: No complex normalization (raw features)
Control 7: Random correction (Gaussian noise with matching std)

Outputs:
results/stage94/STAGE94_NEGATIVE_CONTROLS.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 12: MANDATORY NEGATIVE CONTROLS")
    print("=" * 80)
    
    np.random.seed(42)
    
    oof_df = pd.read_csv("results/stage94/STAGE94_OOF_PREDICTIONS.csv")
    df_feat = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    df_folds = pd.read_csv("results/stage94/stage94_cv_folds.csv")
    df_raw = pd.read_parquet("results/stage94/stage94_raw_features.parquet")
    
    y_true = oof_df["y_true"].values
    y_s76 = oof_df["y_stage76"].values
    c_s94 = oof_df["final_correction"].values
    cv_fold = df_folds["cv_fold"].values
    
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    s76_sse = float(np.sum((y_true - y_s76) ** 2))
    s94_sse = float(np.sum((y_true - oof_df["y_stage94"].values) ** 2))
    
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76", "cv_fold"
    ]
    feat_cols = [c for c in df_feat.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_feat[c])]
    raw_cols = [c for c in df_raw.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_raw[c])]
    
    controls = []
    
    # Baseline & Stage 94 Reference
    controls.append(("Reference", "Stage 76 Baseline Prior", y_s76))
    controls.append(("Champion", "Full Stage 94 System", oof_df["y_stage94"].values))
    
    # Control 1: Shuffled Mechanism Labels / Features
    # Randomly permute feature matrix rows while keeping y_true and y_s76 aligned
    perm_idx = np.random.permutation(len(df_feat))
    oof_c1 = np.zeros(len(df_feat))
    for f in range(5):
        tr = np.where(cv_fold != f)[0]
        val = np.where(cv_fold == f)[0]
        reg1 = HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=40, l2_regularization=12.0, learning_rate=0.03, max_iter=60, random_state=42+f)
        reg1.fit(df_feat.iloc[perm_idx[tr]][feat_cols].values, (y_true - y_s76)[tr])
        oof_c1[val] = reg1.predict(df_feat.iloc[perm_idx[val]][feat_cols].values)
    controls.append(("Control 1", "Shuffled Mechanism Labels", y_s76 + oof_c1))
    
    # Control 2: Wrong-Complex Mechanism Features
    # Swap features across complexes
    comp_unique = df_feat["complex_id"].unique()
    comp_swapped = np.random.permutation(comp_unique)
    comp_map = dict(zip(comp_unique, comp_swapped))
    swap_feat = df_feat.copy()
    for c_orig, c_new in comp_map.items():
        orig_idx = df_feat[df_feat["complex_id"] == c_orig].index
        new_idx = df_feat[df_feat["complex_id"] == c_new].index
        # take new_idx features for orig_idx
        n_need = len(orig_idx)
        sampled = np.random.choice(new_idx, size=n_need, replace=True)
        swap_feat.iloc[orig_idx, swap_feat.columns.get_indexer(feat_cols)] = df_feat.iloc[sampled][feat_cols].values
        
    oof_c2 = np.zeros(len(df_feat))
    for f in range(5):
        tr = np.where(cv_fold != f)[0]
        val = np.where(cv_fold == f)[0]
        reg2 = HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=40, l2_regularization=12.0, learning_rate=0.03, max_iter=60, random_state=42+f)
        reg2.fit(swap_feat.iloc[tr][feat_cols].values, (y_true - y_s76)[tr])
        oof_c2[val] = reg2.predict(swap_feat.iloc[val][feat_cols].values)
    controls.append(("Control 2", "Wrong-Complex Mechanism Features", y_s76 + oof_c2))
    
    # Control 3: Shuffled Stage 76 Predictions
    shuff_s76 = np.random.permutation(y_s76)
    controls.append(("Control 3", "Shuffled Stage 76 Prior", shuff_s76 + c_s94))
    
    # Control 4: Sign Shuffle (randomize sign of active corrections)
    random_signs = np.random.choice([-1.0, 1.0], size=len(c_s94))
    c_c4 = np.abs(c_s94) * random_signs
    controls.append(("Control 4", "Sign Shuffle (Random +/-)", y_s76 + c_c4))
    
    # Control 5: Amplitude Shuffle (keep sign, shuffle magnitudes)
    shuff_mag = np.random.permutation(np.abs(c_s94))
    c_c5 = np.sign(c_s94) * shuff_mag
    controls.append(("Control 5", "Amplitude Shuffle", y_s76 + c_c5))
    
    # Control 6: No Complex Normalization (use raw unnormalized features)
    oof_c6 = np.zeros(len(df_raw))
    for f in range(5):
        tr = np.where(cv_fold != f)[0]
        val = np.where(cv_fold == f)[0]
        reg6 = HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=40, l2_regularization=12.0, learning_rate=0.03, max_iter=60, random_state=42+f)
        reg6.fit(df_raw.iloc[tr][raw_cols].values, (y_true - y_s76)[tr])
        oof_c6[val] = reg6.predict(df_raw.iloc[val][raw_cols].values)
    controls.append(("Control 6", "No Complex Normalization (Raw Features)", y_s76 + oof_c6))
    
    # Control 7: Random Correction (Gaussian noise matching correction std)
    c_std = np.std(c_s94)
    noise_corr = np.random.normal(0.0, c_std, size=len(y_s76))
    controls.append(("Control 7", "Random Gaussian Perturbation", y_s76 + noise_corr))
    
    rows = []
    for code, desc, preds in controls:
        res = y_true - preds
        sse = float(np.sum(res ** 2))
        r2 = float(1.0 - sse / sst)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r = float(np.corrcoef(y_true, preds)[0, 1])
        d_sse = sse - s76_sse
        
        status = "PASS" if ("Control" in code and d_sse > -1.0) or ("Champion" in code and d_sse < 0) or ("Reference" in code) else "FAIL"
        
        rows.append({
            "Control_ID": code,
            "Description": desc,
            "SSE": round(sse, 4),
            "R2": round(r2, 6),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "Pearson_r": round(r, 4),
            "Delta_SSE_vs_S76": round(d_sse, 4),
            "Sanity_Status": status
        })
        
    df_res = pd.DataFrame(rows)
    df_res.to_csv("results/stage94/STAGE94_NEGATIVE_CONTROLS.csv", index=False)
    print("\nNegative Controls Results:")
    print(df_res.to_string(index=False))
    print("\nSaved results/stage94/STAGE94_NEGATIVE_CONTROLS.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
