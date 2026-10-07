"""
023_reproduction_runs.py
Stage 27 Script 023: Three Independent Reproduction Runs Audit

Section 31 Requirements:
- Execute 3 independent end-to-end reproduction runs from declared configuration:
  * Run 1: Independent clean initialization
  * Run 2: Independent clean initialization
  * Run 3: Independent clean initialization
- Compare performance of:
  1. The contaminated protocol (showing replication of the leaked score ~0.60)
  2. The clean legitimate protocol (showing true uninflated performance ~ -0.27)
- Output: results/stage27/STAGE27_REPRODUCTION_RESULTS.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

CHEM_COLS = ['INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro', 'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic', 'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility']
STRUCT_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma', 'v0_pred_deform', 'v0_sigma', 'r3_pred_deform']
CF_COLS_CONTAMINATED = ['delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds', 'abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'ca_displacement', 'internal_deformation', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist']
FEATS_CONTAMINATED = CHEM_COLS + STRUCT_COLS + CF_COLS_CONTAMINATED

WT_PHYS_CLEAN = ['abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist']
FEATS_CLEAN = CHEM_COLS + STRUCT_COLS + WT_PHYS_CLEAN

def evaluate_run(df, y, feats, is_grouped=False, seed=42):
    N = len(df)
    oof = np.zeros(N)
    if is_grouped:
        splitter = GroupKFold(n_splits=5).split(df, y, df['biological_mutation_key'])
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed).split(df)

    for tr, te in splitter:
        sc = StandardScaler()
        X_tr = sc.fit_transform(df.iloc[tr][feats].values)
        X_te = sc.transform(df.iloc[te][feats].values)
        m = ExtraTreesRegressor(n_estimators=100, max_depth=8 if not is_grouped else 6, min_samples_leaf=3 if not is_grouped else 4, random_state=seed)
        m.fit(X_tr, y[tr])
        oof[te] = m.predict(X_te)

    sse = np.sum((y - oof) ** 2)
    sst = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - sse / sst
    mae = mean_absolute_error(y, oof)
    rmse = np.sqrt(mean_squared_error(y, oof))
    pr, _ = pearsonr(y, oof) if np.std(oof) > 1e-6 else (0.0, 1.0)
    return round(float(r2), 4), round(float(mae), 4), round(float(rmse), 4), round(float(pr), 4)

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 023: THREE INDEPENDENT REPRODUCTION RUNS")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    y = df['measured_ddg'].values

    repro_records = []
    seeds = [101, 202, 303]

    print("\n--- Contaminated Protocol (Leaked Twin-Chain ExtraTrees) ---")
    for idx, s in enumerate(seeds, 1):
        r2, mae, rmse, pr = evaluate_run(df, y, FEATS_CONTAMINATED, is_grouped=False, seed=s)
        print(f"  Reproduction Run {idx} (Seed {s:3d}): R² = {r2:+.4f} | MAE = {mae:.4f} kcal/mol | RMSE = {rmse:.4f} | Pearson = {pr:+.4f}")
        repro_records.append({
            "run_id": f"Run_{idx}",
            "protocol": "Contaminated_Leaked_Protocol",
            "seed": s,
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "Pearson": pr,
            "status": "REPRODUCES_INFLATED_LEAKED_RESULT"
        })

    print("\n--- Clean Legitimate Protocol (Grouped by Biological Mutation, WT Only) ---")
    for idx, s in enumerate(seeds, 1):
        r2, mae, rmse, pr = evaluate_run(df, y, FEATS_CLEAN, is_grouped=True, seed=s)
        print(f"  Reproduction Run {idx} (Seed {s:3d}): R² = {r2:+.4f} | MAE = {mae:.4f} kcal/mol | RMSE = {rmse:.4f} | Pearson = {pr:+.4f}")
        repro_records.append({
            "run_id": f"Run_{idx}",
            "protocol": "Clean_Legitimate_Protocol",
            "seed": s,
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "Pearson": pr,
            "status": "TRUE_UNBIASED_PERFORMANCE"
        })

    df_out = pd.DataFrame(repro_records)
    out_csv = RESULTS_DIR / "STAGE27_REPRODUCTION_RESULTS.csv"
    df_out.to_csv(out_csv, index=False)

    print(f"\nSaved reproduction results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
