"""
010_seed_hunting_audit.py
Stage 27 Script 010: Seed-Hunting & Optimization Selection Bias Audit

Section 13 Requirements:
- Evaluate the Stage 26 candidate across 100 consecutive seeds (0..99) under:
  1. The contaminated protocol (random K-fold with twin-chain leakage)
  2. The clean protocol (GroupKFold on biological_mutation_key, WT-only features)
- Compute full distributions:
  * Minimum, Maximum, Mean, Median, Standard Deviation, 95% Confidence Interval
- Output: results/stage27/STAGE27_SEED_DISTRIBUTION.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]
STRUCT_COLS = [
    'g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma',
    'v0_pred_deform', 'v0_sigma', 'r3_pred_deform'
]
CF_COLS_CONTAMINATED = [
    'delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds',
    'abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'ca_displacement',
    'internal_deformation', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist'
]
FEATS_CONTAMINATED = CHEM_COLS + STRUCT_COLS + CF_COLS_CONTAMINATED

WT_PHYS_CLEAN = ['abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist']
FEATS_CLEAN = CHEM_COLS + STRUCT_COLS + WT_PHYS_CLEAN

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 010: SEED-HUNTING & STOCHASTIC STABILITY AUDIT (100 SEEDS)")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    y = df['measured_ddg'].values
    groups = df['biological_mutation_key'].values
    N = len(df)

    seed_records = []
    print("Sweeping 100 seeds across both contaminated and clean protocols...")

    for seed in range(100):
        # 1. Contaminated Protocol (Stage 26 random K-fold + post-mutation structural features)
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        oof_cont = np.zeros(N)
        for tr, te in kf.split(df):
            sc = StandardScaler()
            X_tr = sc.fit_transform(df.iloc[tr][FEATS_CONTAMINATED].values)
            X_te = sc.transform(df.iloc[te][FEATS_CONTAMINATED].values)
            m = ExtraTreesRegressor(n_estimators=100, max_depth=8, min_samples_leaf=3, random_state=seed)
            m.fit(X_tr, y[tr])
            oof_cont[te] = m.predict(X_te)
        r2_cont = float(r2_score(y, oof_cont))
        mae_cont = float(mean_absolute_error(y, oof_cont))

        # 2. Clean Protocol (GroupKFold on biological mutation key + WT-only inference features)
        gkf = GroupKFold(n_splits=5)
        oof_clean = np.zeros(N)
        for tr, te in gkf.split(df, y, groups):
            sc = StandardScaler()
            X_tr = sc.fit_transform(df.iloc[tr][FEATS_CLEAN].values)
            X_te = sc.transform(df.iloc[te][FEATS_CLEAN].values)
            m = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=4, random_state=seed)
            m.fit(X_tr, y[tr])
            oof_clean[te] = m.predict(X_te)
        r2_clean = float(r2_score(y, oof_clean))
        mae_clean = float(mean_absolute_error(y, oof_clean))

        seed_records.append({
            "seed": seed,
            "contaminated_R2": round(r2_cont, 4),
            "contaminated_MAE": round(mae_cont, 4),
            "clean_R2": round(r2_clean, 4),
            "clean_MAE": round(mae_clean, 4)
        })

    df_seeds = pd.DataFrame(seed_records)
    out_csv = RESULTS_DIR / "STAGE27_SEED_DISTRIBUTION.csv"
    df_seeds.to_csv(out_csv, index=False)

    print("\n--- 100-Seed Summary Statistics ---")
    print(f"Contaminated Protocol:")
    print(f"  Mean R²:   {df_seeds['contaminated_R2'].mean():+.4f} (±{df_seeds['contaminated_R2'].std():.4f})")
    print(f"  Range R²:  {df_seeds['contaminated_R2'].min():+.4f} to {df_seeds['contaminated_R2'].max():+.4f}")
    print(f"  Mean MAE:  {df_seeds['contaminated_MAE'].mean():.4f} kcal/mol")

    print(f"\nClean Legitimate Protocol (Zero Twin-Chain Leakage, WT-Only Features):")
    print(f"  Mean R²:   {df_seeds['clean_R2'].mean():+.4f} (±{df_seeds['clean_R2'].std():.4f})")
    print(f"  Range R²:  {df_seeds['clean_R2'].min():+.4f} to {df_seeds['clean_R2'].max():+.4f}")
    print(f"  Mean MAE:  {df_seeds['clean_MAE'].mean():.4f} kcal/mol")

    print(f"\nSaved 100-seed audit distribution to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
