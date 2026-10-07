"""
004_oracle_gap_analysis.py
Stage 28 Script 004: Forensic Oracle Gap Quantification

Section 31 Requirements:
- Build and evaluate the 4 comparative conditions to quantify the exact oracle gap:
  1. Clean Baseline (Zero twin-chain leakage, WT-only features)
  2. Oracle A (Clean grouping, but with forbidden post-mutation mutant structures)
  3. Oracle B (WT-only features, but with forbidden twin-chain cross-fold leakage)
  4. Oracle C (Fully leaked: post-mutation mutant structures + twin-chain leakage)
- Quantify the exact contribution of each forbidden information channel
- Output: results/stage28/STAGE28_ORACLE_GAP_ANALYSIS.csv
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage28"

def main():
    print("=" * 80)
    print("STAGE 28 - SCRIPT 004: FORENSIC ORACLE GAP QUANTIFICATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Datasets
    df_clean_matrix = pd.read_parquet(RESULTS_DIR / "STAGE28_CLEAN_FEATURE_MATRIX.parquet")
    df15 = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage15_m3_structure_ddg.parquet")

    # Add post-mutation oracle features
    post_mut_cols = [
        'pair_id', 'delta_contacts', 'contacts_lost', 'contacts_gained',
        'delta_hbonds', 'ca_displacement', 'internal_deformation'
    ]
    df_combined = df_clean_matrix.merge(df15[post_mut_cols], on='pair_id', how='left')

    # Impute missing oracle features if any
    for c in ['delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds', 'ca_displacement', 'internal_deformation']:
        df_combined[c] = df_combined[c].fillna(df_combined[c].median())

    y = df_combined['measured_delta_delta_G'].values
    groups = df_combined['biological_mutation_key'].values
    N = len(df_combined)

    # Clean features list from manifest
    import json
    manifest = json.load(open(RESULTS_DIR / "STAGE28_FEATURE_MANIFEST.json"))
    clean_feats = manifest['feature_list']
    oracle_feats = clean_feats + ['delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds', 'ca_displacement', 'internal_deformation']

    def run_cv(feats, is_grouped):
        oof = np.zeros(N)
        if is_grouped:
            splitter = GroupKFold(n_splits=5).split(df_combined, y, groups)
        else:
            splitter = KFold(n_splits=5, shuffle=True, random_state=42).split(df_combined)

        for tr, te in splitter:
            sc = StandardScaler()
            X_tr = sc.fit_transform(df_combined.iloc[tr][feats].values)
            X_te = sc.transform(df_combined.iloc[te][feats].values)
            m = ExtraTreesRegressor(n_estimators=100, max_depth=8, min_samples_leaf=3, random_state=42)
            m.fit(X_tr, y[tr])
            oof[te] = m.predict(X_te)

        sse = np.sum((y - oof) ** 2)
        sst = np.sum((y - np.mean(y)) ** 2)
        r2 = float(1.0 - sse / sst)
        mae = float(mean_absolute_error(y, oof))
        rmse = float(np.sqrt(mean_squared_error(y, oof)))
        pr, _ = pearsonr(y, oof) if np.std(oof) > 1e-6 else (0.0, 1.0)
        return r2, mae, rmse, pr

    conditions = [
        ("Clean_Baseline_Deployable", clean_feats, True, "Legitimate clean-room evaluation (GroupKFold by biological mutation, WT-only features)"),
        ("Oracle_A_Post_Mutation_Structures", oracle_feats, True, "Clean grouping, but with forbidden experimental post-mutation mutant structures"),
        ("Oracle_B_Twin_Chain_Leakage", clean_feats, False, "WT-only features, but with forbidden homodimeric twin-chain cross-fold leakage"),
        ("Oracle_C_Fully_Leaked_Stage26", oracle_feats, False, "Both post-mutation mutant structures and twin-chain leakage simultaneously (The invalid Stage 26 candidate)")
    ]

    records = []
    print("Evaluating Oracle Gap Conditions...")
    for name, feats, is_grp, desc in conditions:
        r2, mae, rmse, pr = run_cv(feats, is_grp)
        print(f"  [{name:34s}] R² = {r2:+.4f} | MAE = {mae:.4f} kcal/mol | RMSE = {rmse:.4f} | Pearson = {pr:+.4f}")
        records.append({
            "condition": name,
            "R2": round(r2, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "Pearson": round(float(pr), 4),
            "is_deployable": bool(name == "Clean_Baseline_Deployable"),
            "description": desc
        })

    df_records = pd.DataFrame(records)
    r2_clean = df_records[df_records['condition'] == 'Clean_Baseline_Deployable']['R2'].iloc[0]
    df_records['spurious_R2_gain_over_clean'] = (df_records['R2'] - r2_clean).round(4)

    out_csv = RESULTS_DIR / "STAGE28_ORACLE_GAP_ANALYSIS.csv"
    df_records.to_csv(out_csv, index=False)

    print(f"\nSaved Oracle Gap Analysis to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
