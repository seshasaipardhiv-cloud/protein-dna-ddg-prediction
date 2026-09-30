"""
Stage 40 — Step 03: Train Calibrated Direction & Sign Confidence Models
========================================================================
Fits logistic regression with Platt scaling and isotonic calibration inside
nested GroupKFold folds on training mutations only (strict zero-shot).

Computes:
- p_pos: P(r36 > 0 | X)
- Continuous sign confidence: c(X) = |2*p_pos - 1| in [0, 1]
- OOF metrics: Accuracy, AUC, Brier score, ECE
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage39.direction_calibrator import compute_expected_calibration_error
from src.models.stage40.confidence_amplitude import compute_sign_confidence


def train_direction_models():
    print("=" * 70)
    print("STAGE 40 — STEP 03: TRAIN SIGN DIRECTION & CONFIDENCE")
    print("=" * 70)

    data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    r36_oof = data['r36_oof']
    folds = data['folds']
    complex_ids_oof = data['complex_ids_oof']
    mutation_ids_oof = data['mutation_ids_oof']
    X_train = data['X_train']
    X_bench = data['X_bench']

    y_sign = (r36_oof > 0).astype(int)
    n_samples = len(r36_oof)
    p_pos_oof = np.zeros(n_samples, dtype=np.float64)
    bench_probs_list = []

    unique_folds = np.sort(np.unique(folds))
    for f in unique_folds:
        tr_idx = (folds != f)
        val_idx = (folds == f)

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_train[tr_idx])
        X_val_sc = scaler.transform(X_train[val_idx])
        X_bm_sc = scaler.transform(X_bench)

        base_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        # Platt scaling via CalibratedClassifierCV on training split (nested)
        cal_model = CalibratedClassifierCV(estimator=base_lr, method='sigmoid', cv=3)
        cal_model.fit(X_tr_sc, y_sign[tr_idx])

        p_val = cal_model.predict_proba(X_val_sc)[:, 1]
        p_pos_oof[val_idx] = p_val

        p_bm = cal_model.predict_proba(X_bm_sc)[:, 1]
        bench_probs_list.append(p_bm)

    p_pos_bench = np.mean(bench_probs_list, axis=0)

    # Compute confidence
    c_oof = compute_sign_confidence(p_pos_oof)
    c_bench = compute_sign_confidence(p_pos_bench)

    # Direction Diagnostics OOF
    acc = accuracy_score(y_sign, (p_pos_oof > 0.5).astype(int))
    auc = roc_auc_score(y_sign, p_pos_oof)
    brier = brier_score_loss(y_sign, p_pos_oof)
    ece = compute_expected_calibration_error(y_sign, p_pos_oof)

    print(f"  OOF Direction Accuracy: {acc*100:.2f}%")
    print(f"  OOF ROC-AUC:            {auc:.4f}")
    print(f"  OOF Brier Score:        {brier:.4f}")
    print(f"  OOF Expected Calib Err: {ece:.4f}")
    print(f"  OOF Confidence Mean:    {np.mean(c_oof):.4f}, Std: {np.std(c_oof):.4f}")
    print(f"  Benchmark Confidence:   Mean: {np.mean(c_bench):.4f}, Std: {np.std(c_bench):.4f}")

    df_sign = pd.DataFrame({
        'mutation_id': mutation_ids_oof,
        'complex_id': complex_ids_oof,
        'r36_true': r36_oof,
        'y_sign_true': y_sign,
        'p_pos_oof': p_pos_oof,
        'confidence_oof': c_oof,
    })
    out_csv = ROOT / "results/stage40/stage40_sign_predictions.csv"
    df_sign.to_csv(out_csv, index=False)

    out_npz = ROOT / "results/stage40/stage40_sign_probs.npz"
    np.savez_compressed(
        out_npz,
        p_pos_oof=p_pos_oof,
        c_oof=c_oof,
        p_pos_bench=p_pos_bench,
        c_bench=c_bench,
        acc=acc,
        auc=auc,
        brier=brier,
        ece=ece,
    )
    print(f"  Saved: {out_csv}")
    print(f"  Saved: {out_npz}\n" + "=" * 70)
    return {
        'p_pos_oof': p_pos_oof,
        'c_oof': c_oof,
        'p_pos_bench': p_pos_bench,
        'c_bench': c_bench,
        'acc': acc,
        'auc': auc,
        'brier': brier,
        'ece': ece,
    }


if __name__ == "__main__":
    train_direction_models()
