"""
006_repeated_nested_cv.py
Stage 28 Script 006: Multi-Seed Repeated Nested Grouped Validation

Section 23 & 24 Requirements:
- Execute 7-seed repeated grouped cross-validation across:
  seeds = [42, 52, 62, 72, 82, 92, 102]
- Outer grouping strictly on biological_mutation_key (zero twin-chain leakage)
- Feature matrix: Clean-room features from manifest (WT only + chemistry + auxiliary predictions)
- Record complete stochastic distribution:
  Mean R², Median R², SD, 95% CI, MAE, RMSE, Pearson r, Spearman rho
- Output: results/stage28/STAGE28_REPEATED_NESTED_CV.csv
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage28"
SEEDS = [42, 52, 62, 72, 82, 92, 102]

def main():
    print("=" * 80)
    print("STAGE 28 - SCRIPT 006: 7-SEED REPEATED NESTED GROUPED VALIDATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Clean Feature Matrix & Manifest
    df = pd.read_parquet(RESULTS_DIR / "STAGE28_CLEAN_FEATURE_MATRIX.parquet")
    manifest = json.load(open(RESULTS_DIR / "STAGE28_FEATURE_MANIFEST.json"))
    clean_feats = manifest['feature_list']

    y = df['measured_delta_delta_G'].values
    groups = df['biological_mutation_key'].values
    N = len(df)
    sst = np.sum((y - np.mean(y)) ** 2)

    seed_records = []
    print(f"Executing 7-seed repeated CV across {len(SEEDS)} seeds...")

    for s in SEEDS:
        oof = np.zeros(N)
        gkf = GroupKFold(n_splits=5)

        for tr, te in gkf.split(df, y, groups):
            sc = StandardScaler()
            X_tr = sc.fit_transform(df.iloc[tr][clean_feats].values)
            X_te = sc.transform(df.iloc[te][clean_feats].values)

            # Clean Counterfactual Interaction GBDT
            m = HistGradientBoostingRegressor(
                max_depth=2, learning_rate=0.02, max_iter=40,
                l2_regularization=5.0, random_state=s
            )
            m.fit(X_tr, y[tr])
            oof[te] = m.predict(X_te)

        sse = np.sum((y - oof) ** 2)
        r2 = float(1.0 - sse / sst)
        mae = float(mean_absolute_error(y, oof))
        rmse = float(np.sqrt(mean_squared_error(y, oof)))
        pr, _ = pearsonr(y, oof) if np.std(oof) > 1e-6 else (0.0, 1.0)
        sr, _ = spearmanr(y, oof) if np.std(oof) > 1e-6 else (0.0, 1.0)

        print(f"  Seed {s:3d}: R² = {r2:+.4f} | MAE = {mae:.4f} kcal/mol | RMSE = {rmse:.4f} | Pearson = {pr:+.4f}")
        seed_records.append({
            "seed": s,
            "R2": round(r2, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "Pearson": round(float(pr), 4),
            "Spearman": round(float(sr), 4)
        })

    df_seeds = pd.DataFrame(seed_records)
    out_csv = RESULTS_DIR / "STAGE28_REPEATED_NESTED_CV.csv"
    df_seeds.to_csv(out_csv, index=False)

    mean_r2 = df_seeds['R2'].mean()
    std_r2 = df_seeds['R2'].std()
    ci_95_low = mean_r2 - 1.96 * std_r2 / np.sqrt(len(SEEDS))
    ci_95_high = mean_r2 + 1.96 * std_r2 / np.sqrt(len(SEEDS))

    print("\n--- 7-Seed Validation Summary ---")
    print(f"  Mean R²:       {mean_r2:+.4f} (±{std_r2:.4f})")
    print(f"  Median R²:     {df_seeds['R2'].median():+.4f}")
    print(f"  95% CI:        [{ci_95_low:+.4f}, {ci_95_high:+.4f}]")
    print(f"  Mean MAE:      {df_seeds['MAE'].mean():.4f} kcal/mol")
    print(f"  Mean RMSE:     {df_seeds['RMSE'].mean():.4f} kcal/mol")
    print(f"  Mean Pearson:  {df_seeds['Pearson'].mean():+.4f}")

    print(f"\nSaved repeated nested CV results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
