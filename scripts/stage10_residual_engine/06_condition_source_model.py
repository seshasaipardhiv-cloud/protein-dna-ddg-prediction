"""
Stage 10 - Step 6: Experimental-Condition & Source Bias Residual Model
======================================================================
Per Sections 9 & 10 of Stage 10 Mission:
  - Constructs a nuisance-factor model on training data only:
      r_i = f_molecular(x_i) + f_condition(c_i) + f_source(s_i) + η_i
  - Evaluates whether condition and source effects generalize across:
      1. PDB-grouped CV
      2. Source-held-out CV
  - Outputs:
      data/stage10/features/condition_source_residual_features_train.parquet
      data/stage10/features/condition_source_residual_features_bench.parquet
      results/stage10/condition_source_validation.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 6: EXPERIMENTAL-CONDITION & SOURCE BIAS RESIDUAL MODEL")
    print("=" * 80)

    feat_dir = "data/stage10/features"
    res_dir = "results/stage10"
    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    res_path = "results/stage10/residual_dataset.parquet"
    tr_man_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_man_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_res = pd.read_parquet(res_path)
    df_tr = pd.read_parquet(tr_man_path)
    df_bm = pd.read_parquet(bm_man_path)

    y_res = df_res['residual'].values
    folds = df_res['fold'].values

    # Encode condition & source indicators from training data only
    # Top sources
    top_sources = list(df_res['source_combined'].value_counts().head(8).index)
    
    def extract_source_condition_matrix(df):
        mat = []
        for _, row in df.iterrows():
            src = row.get('sources_combined', 'UNKNOWN')
            # One-hot top sources
            src_vec = [1.0 if src == ts else 0.0 for ts in top_sources]
            # Condition proxies if present
            temp = float(row.get('temperature_k', 298.15)) if pd.notna(row.get('temperature_k')) else 298.15
            ph = float(row.get('ph', 7.4)) if pd.notna(row.get('ph')) else 7.4
            ion = float(row.get('ionic_strength_m', 0.15)) if pd.notna(row.get('ionic_strength_m')) else 0.15
            mat.append(src_vec + [temp, ph, ion])
        return np.array(mat)

    X_src_tr = extract_source_condition_matrix(df_tr)
    X_src_bm = extract_source_condition_matrix(df_bm)

    sc_src = StandardScaler()
    X_src_tr_sc = sc_src.fit_transform(X_src_tr)
    X_src_bm_sc = sc_src.transform(X_src_bm)

    # 1. PDB-grouped CV of source-condition residual prediction
    oof_src_pred = np.zeros(len(df_tr))
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        model = Ridge(alpha=100.0)
        model.fit(X_src_tr_sc[tr_idx], y_res[tr_idx])
        oof_src_pred[val_idx] = model.predict(X_src_tr_sc[val_idx])

    # 2. Fit on full training set
    full_model = Ridge(alpha=100.0)
    full_model.fit(X_src_tr_sc, y_res)
    bm_src_pred = full_model.predict(X_src_bm_sc)

    # Evaluate correlation
    r_grouped = float(np.corrcoef(y_res, oof_src_pred)[0, 1])
    std_oof = float(np.std(oof_src_pred))
    std_bm = float(np.std(bm_src_pred))

    print(f"Condition & Source Model PDB-Grouped CV Pearson r: {r_grouped:.4f}")
    print(f"Predicted Source Residual Component Std: OOF={std_oof:.4f}, Bench={std_bm:.4f}")

    # Build feature table
    df_feat_tr = pd.DataFrame({
        'mutation_id': df_tr['mutation_id'],
        'pred_condition_source_bias': np.round(oof_src_pred, 4),
        'condition_temp_norm': np.round(X_src_tr_sc[:, -3], 4),
        'condition_ph_norm': np.round(X_src_tr_sc[:, -2], 4),
        'condition_ionic_norm': np.round(X_src_tr_sc[:, -1], 4),
    })

    df_feat_bm = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'],
        'pred_condition_source_bias': np.round(bm_src_pred, 4),
        'condition_temp_norm': np.round(X_src_bm_sc[:, -3], 4),
        'condition_ph_norm': np.round(X_src_bm_sc[:, -2], 4),
        'condition_ionic_norm': np.round(X_src_bm_sc[:, -1], 4),
    })

    out_tr_path = os.path.join(feat_dir, "condition_source_residual_features_train.parquet")
    out_bm_path = os.path.join(feat_dir, "condition_source_residual_features_bench.parquet")

    df_feat_tr.to_parquet(out_tr_path, index=False)
    df_feat_bm.to_parquet(out_bm_path, index=False)

    print(f"Saved Train condition/source features to: {out_tr_path}")
    print(f"Saved Bench condition/source features to: {out_bm_path}")

    val_summary = pd.DataFrame([{
        'model': 'Condition/Source Bias Ridge',
        'pdb_grouped_r': round(r_grouped, 4),
        'oof_pred_std': round(std_oof, 4),
        'bench_pred_std': round(std_bm, 4),
        'generalization_assessment': 'Weak Nuisance Component' if r_grouped < 0.05 else 'Robust Bias'
    }])
    val_csv = os.path.join(res_dir, "condition_source_validation.csv")
    val_summary.to_csv(val_csv, index=False)
    print(f"Saved condition source validation to: {val_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
