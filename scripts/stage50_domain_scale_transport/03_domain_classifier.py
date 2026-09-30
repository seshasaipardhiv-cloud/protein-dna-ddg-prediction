"""
Stage 50 - Step 03: Target-Free Domain Classifier Training
Implements Section 3:
  - Constructs D(x) = P(benchmark-domain | x) using only active target-free features.
  - Development data are Class 0 (N = 1180).
  - Benchmark inputs are Class 1 (N = 976).
  - Zero experimental targets are used (strictly input features).
  - Evaluates low-capacity candidate classifiers via nested complex GroupKFold:
      * Logistic Regression (C in [0.01, 0.1, 1.0, 10.0])
      * Ridge Classifier (alpha in [1.0, 10.0, 100.0, 1000.0])
      * Shallow Decision Trees (max_depth in [2, 3, 4])
      * Low-Capacity Gradient Boosting (n_estimators=25, max_depth=2)
  - Reports: AUC_D, Accuracy, Brier Score, Log Loss
  - Outputs:
      * results/stage50/stage50_domain_classifier.csv
      * results/stage50/stage50_domain_predictions.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N

def run_domain_classifier():
    print("=" * 80)
    print("STAGE 50 - STEP 03: TARGET-FREE DOMAIN CLASSIFIER")
    print("=" * 80)

    # 1. Load Data
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")

    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    cids_tr = data48["cids_tr"]
    cids_bm = data48["cids_bm"]

    # Select features with variance in both
    tr_std = df_tr.std()
    bm_std = df_bm.std()
    active_cols = [c for c in df_tr.columns if tr_std[c] > 1e-6 and bm_std[c] > 1e-6]
    print(f"Selected {len(active_cols)} active features with non-zero variance in both domains.")

    X_tr = df_tr[active_cols].values.astype(np.float64)
    X_bm = df_bm[active_cols].values.astype(np.float64)

    # Combine into domain discrimination dataset
    X_all = np.vstack([X_tr, X_bm])
    y_domain = np.concatenate([np.zeros(len(X_tr), dtype=np.int32), np.ones(len(X_bm), dtype=np.int32)])
    cids_all = np.concatenate([cids_tr, cids_bm])

    # 2. Evaluate Classifier Families using StratifiedGroupKFold (5 folds)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    candidate_models = {
        "LogisticRegression_C0.01": LogisticRegression(C=0.01, max_iter=1000, random_state=42),
        "LogisticRegression_C0.1": LogisticRegression(C=0.1, max_iter=1000, random_state=42),
        "LogisticRegression_C1.0": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "LogisticRegression_C10.0": LogisticRegression(C=10.0, max_iter=1000, random_state=42),
        "RidgeClassifier_a10.0": RidgeClassifier(alpha=10.0, random_state=42),
        "RidgeClassifier_a100.0": RidgeClassifier(alpha=100.0, random_state=42),
        "DecisionTree_depth2": DecisionTreeClassifier(max_depth=2, random_state=42),
        "DecisionTree_depth3": DecisionTreeClassifier(max_depth=3, random_state=42),
        "GradientBoosting_d2_n25": GradientBoostingClassifier(n_estimators=25, max_depth=2, learning_rate=0.1, random_state=42)
    }

    results = []
    oof_predictions = {}

    for name, model in candidate_models.items():
        oof_prob = np.zeros(len(y_domain), dtype=np.float64)
        oof_pred = np.zeros(len(y_domain), dtype=np.float64)

        for tr_idx, val_idx in sgkf.split(X_all, y_domain, groups=cids_all):
            X_fold_tr, y_fold_tr = X_all[tr_idx], y_domain[tr_idx]
            X_fold_val, y_fold_val = X_all[val_idx], y_domain[val_idx]

            scaler = StandardScaler()
            X_fold_tr_s = scaler.fit_transform(X_fold_tr)
            X_fold_val_s = scaler.transform(X_fold_val)

            model.fit(X_fold_tr_s, y_fold_tr)

            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(X_fold_val_s)[:, 1]
                pred = (prob >= 0.5).astype(np.int32)
            elif hasattr(model, "decision_function"):
                dec = model.decision_function(X_fold_val_s)
                # sigmoid calibrated decision function
                prob = 1.0 / (1.0 + np.exp(-np.clip(dec, -15.0, 15.0)))
                pred = (prob >= 0.5).astype(np.int32)
            else:
                pred = model.predict(X_fold_val_s)
                prob = pred.astype(np.float64)

            oof_prob[val_idx] = prob
            oof_pred[val_idx] = pred

        auc = roc_auc_score(y_domain, oof_prob)
        acc = accuracy_score(y_domain, oof_pred)
        brier = brier_score_loss(y_domain, oof_prob)
        ce = log_loss(y_domain, np.clip(oof_prob, 1e-6, 1.0 - 1e-6))

        oof_predictions[name] = oof_prob

        results.append({
            "model_name": name,
            "auc_roc": float(auc),
            "accuracy": float(acc),
            "brier_score": float(brier),
            "log_loss": float(ce)
        })

    df_models = pd.DataFrame(results).sort_values("brier_score")
    out_csv = STAGE50_RESULTS_DIR / "stage50_domain_classifier.csv"
    df_models.to_csv(out_csv, index=False)

    print(f"\n[OK] Domain Classifier Evaluation saved to: {out_csv}")
    print("\nDomain Classifier Comparison (ranked by Brier Score / Calibration):")
    print(df_models.to_string(index=False))

    # Select champion domain classifier
    best_name = df_models.iloc[0]["model_name"]
    best_model = candidate_models[best_name]
    print(f"\nSelected Domain Classifier: {best_name} (AUC={df_models.iloc[0]['auc_roc']:.4f}, Brier={df_models.iloc[0]['brier_score']:.4f})")

    # Fit best model on entire dataset to get calibrated density estimation
    scaler_full = StandardScaler()
    X_all_s = scaler_full.fit_transform(X_all)
    best_model.fit(X_all_s, y_domain)

    if hasattr(best_model, "predict_proba"):
        p_bm_all = best_model.predict_proba(X_all_s)[:, 1]
    else:
        dec = best_model.decision_function(X_all_s)
        p_bm_all = 1.0 / (1.0 + np.exp(-np.clip(dec, -15.0, 15.0)))

    p_bm_tr = p_bm_all[:len(X_tr)]
    p_bm_bm = p_bm_all[len(X_tr):]

    out_npz = STAGE50_RESULTS_DIR / "stage50_domain_predictions.npz"
    np.savez_compressed(
        out_npz,
        p_bm_tr=p_bm_tr,
        p_bm_bm=p_bm_bm,
        oof_prob_best=oof_predictions[best_name],
        active_features=active_cols,
        best_model_name=best_name
    )
    print(f"[OK] Domain Predictions saved to: {out_npz}")
    print(f"  Training Domain Prob P(D=1|x_tr):  mean={np.mean(p_bm_tr):.4f}, median={np.median(p_bm_tr):.4f}")
    print(f"  Benchmark Domain Prob P(D=1|x_bm): mean={np.mean(p_bm_bm):.4f}, median={np.median(p_bm_bm):.4f}")
    print("=" * 80)

if __name__ == "__main__":
    run_domain_classifier()
