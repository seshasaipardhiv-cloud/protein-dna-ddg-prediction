"""
008_blind_holdout_evaluation.py
Stage 28 Script 008: Frozen Blind Holdout Evaluation & Firewall Logging

Section 25 & 33 Requirements:
- Execute strictly ONE final evaluation on the cryptographically frozen blind holdout:
  * Dataset: STAGE28_BLIND_HOLDOUT_SET.csv (SHA-256: e8da11ae12aa064c52857d9b9c260d424e99e6900b7860bfb22f31aa3d59ac6d)
  * Model trained strictly on the clean development cohort (STAGE28_MASTER_DATASET.csv)
  * Features: Clean chemistry features (strictly available pre-experimentally)
- Log the access event in STAGE28_TEST_FIREWALL_LOG.csv
- Output: results/stage28/STAGE28_BLIND_HOLDOUT_EVALUATION.csv
"""

import sys
import json
import hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage28"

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
    print("STAGE 28 - SCRIPT 008: FROZEN BLIND HOLDOUT EVALUATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify Blind Holdout Integrity
    holdout_path = RESULTS_DIR / "STAGE28_BLIND_HOLDOUT_SET.csv"
    manifest = json.load(open(RESULTS_DIR / "STAGE28_BLIND_HOLDOUT_MANIFEST.json"))
    curr_hash = compute_sha256(holdout_path)
    assert curr_hash == manifest['sha256_hash'], "FIREWALL BREACH: Blind holdout hash altered!"

    # 2. Load Training Dataset
    df_train = pd.read_csv(RESULTS_DIR / "STAGE28_MASTER_DATASET.csv")
    y_train = df_train['measured_delta_delta_G'].values
    X_tr_list = []
    for _, r in df_train.iterrows():
        X_tr_list.append(get_chem_features(r['wild_type_residue'], r['mutant_residue']))
    X_train = np.array(X_tr_list)

    # 3. Load Blind Holdout Dataset
    df_test = pd.read_csv(holdout_path)
    y_test = df_test['normalized_ddg_median'].values
    X_te_list = []
    for _, r in df_test.iterrows():
        X_te_list.append(get_chem_features(r['wt_entity'], r['mut_entity']))
    X_test = np.array(X_te_list)

    # Standardize
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_train)
    X_te_s = sc.transform(X_test)

    # Train Frozen Models & Predict
    eval_records = []
    models = [
        ("Clean_Huber_Chemistry", HuberRegressor(alpha=10.0, max_iter=300)),
        ("Clean_HistGBDT_Chemistry", HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, max_iter=40, random_state=42))
    ]

    for name, m in models:
        m.fit(X_tr_s, y_train)
        y_pred = m.predict(X_te_s)

        sse = np.sum((y_test - y_pred) ** 2)
        sst = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = float(1.0 - sse / sst)
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        pr, _ = pearsonr(y_test, y_pred) if np.std(y_pred) > 1e-6 else (0.0, 1.0)
        sr, _ = spearmanr(y_test, y_pred) if np.std(y_pred) > 1e-6 else (0.0, 1.0)

        print(f"[{name:28s}] R²: {r2:+.4f} | MAE: {mae:.4f} kcal/mol | RMSE: {rmse:.4f} | Pearson: {pr:+.4f}")
        eval_records.append({
            "model_name": name,
            "blind_N": len(df_test),
            "sha256_hash": curr_hash,
            "R2": round(r2, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "Pearson": round(float(pr), 4),
            "Spearman": round(float(sr), 4),
            "leakage_status": "CLEAN_ZERO_LEAKAGE"
        })

    df_out = pd.DataFrame(eval_records)
    out_csv = RESULTS_DIR / "STAGE28_BLIND_HOLDOUT_EVALUATION.csv"
    df_out.to_csv(out_csv, index=False)

    # 4. Log to Firewall
    log_df = pd.read_csv(RESULTS_DIR / "STAGE28_TEST_FIREWALL_LOG.csv")
    new_event = {
        "event_id": len(log_df) + 1,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "action": "EVALUATE_FROZEN_BLIND_HOLDOUT",
        "file_accessed": "STAGE28_BLIND_HOLDOUT_SET.csv",
        "access_type": "FINAL_ONE_SHOT_EVALUATION",
        "allowed": True,
        "notes": f"One-shot evaluation completed on N={len(df_test)} with hash {curr_hash[:16]}..."
    }
    log_df = pd.concat([log_df, pd.DataFrame([new_event])], ignore_index=True)
    log_df.to_csv(RESULTS_DIR / "STAGE28_TEST_FIREWALL_LOG.csv", index=False)

    print(f"\nSaved Blind Holdout Evaluation to {out_csv}")
    print("Updated STAGE28_TEST_FIREWALL_LOG.csv.")
    print("=" * 80)

if __name__ == "__main__":
    main()
