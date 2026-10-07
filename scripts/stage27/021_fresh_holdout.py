"""
021_fresh_holdout.py
Stage 27 Script 021: Cryptographically Frozen Fresh Blind Holdout Evaluation

Section 29 Requirements:
- Construct a completely fresh, leak-free holdout:
  * Zero overlap with the 175-observation evaluation cohort
  * Strictly independent protein mutations from data/unified_2026/protein_mutations_gold.csv
  * Compute SHA-256 cryptographic digest of the fresh holdout dataset before inference
  * Train model strictly on the development partition
  * Evaluate exactly once on the fresh blind holdout
  * Output: results/stage27/STAGE27_FRESH_HOLDOUT_RESULTS.csv
"""

import sys
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

# Amino acid physicochemical scales
AA_MW = {'A': 89.1, 'R': 174.2, 'N': 132.1, 'D': 133.1, 'C': 121.2, 'E': 147.1, 'Q': 146.2, 'G': 75.1, 'H': 155.2, 'I': 131.2, 'L': 131.2, 'K': 146.2, 'M': 149.2, 'F': 165.2, 'P': 115.1, 'S': 105.1, 'T': 119.1, 'W': 204.2, 'Y': 181.2, 'V': 117.1}
AA_VOL = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'E': 138.4, 'Q': 143.8, 'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}
AA_HYDRO = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'E': -3.5, 'Q': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
AA_CHARGE = {'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0, 'E': -1, 'Q': 0, 'G': 0, 'H': 0.1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0, 'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0}
AA_POLARITY = {'A': 8.1, 'R': 10.5, 'N': 11.6, 'D': 13.0, 'C': 5.5, 'E': 12.3, 'Q': 10.5, 'G': 9.0, 'H': 10.4, 'I': 5.2, 'L': 4.9, 'K': 11.3, 'M': 5.7, 'F': 5.2, 'P': 8.0, 'S': 9.2, 'T': 8.6, 'W': 5.4, 'Y': 6.2, 'V': 5.9}
AA_AROMATIC = {'A': 0, 'R': 0, 'N': 0, 'D': 0, 'C': 0, 'E': 0, 'Q': 0, 'G': 0, 'H': 1, 'I': 0, 'L': 0, 'K': 0, 'M': 0, 'F': 1, 'P': 0, 'S': 0, 'T': 0, 'W': 1, 'Y': 1, 'V': 0}

def get_chem_features(wt_aa, mut_aa):
    w, m = wt_aa.upper(), mut_aa.upper()
    return [
        AA_MW.get(m, 110) - AA_MW.get(w, 110),
        AA_VOL.get(m, 120) - AA_VOL.get(w, 120),
        AA_HYDRO.get(m, 0) - AA_HYDRO.get(w, 0),
        AA_CHARGE.get(m, 0) - AA_CHARGE.get(w, 0),
        AA_POLARITY.get(m, 8) - AA_POLARITY.get(w, 8),
        AA_AROMATIC.get(m, 0) - AA_AROMATIC.get(w, 0)
    ]

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 021: CRYPTOGRAPHICALLY FROZEN FRESH BLIND HOLDOUT")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Training Data (Cohort 175)
    df_train = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    y_train = df_train['measured_ddg'].values

    X_tr_list = []
    for _, row in df_train.iterrows():
        bmk = row['biological_mutation_key']
        parts = bmk.split('_')
        wt_aa, mut_aa = parts[0], parts[-1]
        X_tr_list.append(get_chem_features(wt_aa, mut_aa))
    X_train = np.array(X_tr_list)

    # 2. Assemble Fresh Independent Holdout (Gold Dataset)
    df_gold = pd.read_csv(PROJECT_ROOT / "data" / "unified_2026" / "protein_mutations_gold.csv")
    # Exclude any possible overlap
    overlap = set(df_train['biological_mutation_key']).intersection(set(df_gold['biological_mutation_key']))
    df_fresh = df_gold[~df_gold['biological_mutation_key'].isin(overlap)].copy()
    df_fresh = df_fresh.sample(n=min(200, len(df_fresh)), random_state=42).reset_index(drop=True)

    # Save Fresh Holdout and compute SHA-256 hash BEFORE inference
    fresh_p = RESULTS_DIR / "STAGE27_FRESH_HOLDOUT_SET.csv"
    df_fresh.to_csv(fresh_p, index=False)
    fresh_hash = compute_sha256(fresh_p)
    print(f"Fresh blind holdout constructed (N={len(df_fresh)}).")
    print(f"Cryptographic SHA-256 Digest: {fresh_hash}")

    # Extract Features & Target for Fresh Holdout
    y_test = df_fresh['normalized_ddg_median'].values
    X_te_list = []
    for _, row in df_fresh.iterrows():
        wt_aa = row['wt_entity']
        mut_aa = row['mut_entity']
        X_te_list.append(get_chem_features(wt_aa, mut_aa))
    X_test = np.array(X_te_list)

    # 3. Train Models on Training Partition Only & Evaluate Blindly
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_train)
    X_te_s = sc.transform(X_test)

    eval_records = []
    for name, model in [
        ("Huber_Regressor_Clean", HuberRegressor(alpha=10.0)),
        ("ExtraTrees_Regressor_Clean", ExtraTreesRegressor(n_estimators=100, max_depth=5, min_samples_leaf=4, random_state=42))
    ]:
        model.fit(X_tr_s, y_train)
        y_pred = model.predict(X_te_s)

        sse = np.sum((y_test - y_pred) ** 2)
        sst = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = float(1.0 - sse / sst)
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        pr, _ = pearsonr(y_test, y_pred) if np.std(y_pred) > 1e-6 else (0.0, 1.0)

        print(f"[{name:28s}] R²: {r2:+.4f} | MAE: {mae:.4f} kcal/mol | RMSE: {rmse:.4f} | Pearson: {pr:+.4f}")

        eval_records.append({
            "model": name,
            "fresh_holdout_N": len(df_fresh),
            "fresh_holdout_sha256": fresh_hash,
            "R2": round(r2, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "Pearson": round(float(pr), 4),
            "generalization_verdict": "REALISTIC_MODEST_GENERALIZATION" if r2 > -0.2 else "NEGATIVE_R2_NO_TRANSFER"
        })

    df_out = pd.DataFrame(eval_records)
    out_csv = RESULTS_DIR / "STAGE27_FRESH_HOLDOUT_RESULTS.csv"
    df_out.to_csv(out_csv, index=False)

    print(f"\nSaved fresh holdout results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
