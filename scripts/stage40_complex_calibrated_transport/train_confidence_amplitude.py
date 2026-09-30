"""
Stage 40 — Step 04: Train Monotonic Confidence-to-Amplitude Models
===================================================================
Fits conservative non-decreasing mappings from sign confidence c to expected residual amplitude m(c)
inside nested GroupKFold folds on training mutations only (strict zero-shot).

Compares:
1. Conditional median:      median(|r36| | c-bin)
2. Trimmed conditional mean: 10% trimmed mean(|r36| | c-bin)
3. Lower quantile:          Q_0.35(|r36| | c-bin)
4. Empirical Bayes shrinkage: lambda * m_k + (1-lambda) * m_global
5. Monotonic isotonic curve
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40.confidence_amplitude import ConfidenceAmplitudeModel


def train_confidence_amplitude_models():
    print("=" * 70)
    print("STAGE 40 — STEP 04: TRAIN CONFIDENCE-TO-AMPLITUDE MODELS")
    print("=" * 70)

    # 1. Load OOF residuals and confidence probabilities
    res_data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    r36_oof = res_data['r36_oof']
    folds = res_data['folds']
    mutation_ids_oof = res_data['mutation_ids_oof']

    sign_data = np.load(ROOT / "results/stage40/stage40_sign_probs.npz", allow_pickle=True)
    c_oof = sign_data['c_oof']
    c_bench = sign_data['c_bench']

    abs_r36_oof = np.abs(r36_oof)
    n_samples = len(r36_oof)
    n_bench = len(c_bench)

    estimators = [
        ('median', 'piecewise_constant'),
        ('trimmed_mean', 'piecewise_constant'),
        ('lower_quantile', 'piecewise_constant'),
        ('shrinkage', 'piecewise_constant'),
        ('median', 'isotonic'),
    ]

    model_names = [
        'amp_conditional_median',
        'amp_trimmed_mean',
        'amp_lower_quantile_q35',
        'amp_shrinkage',
        'amp_monotonic_isotonic',
    ]

    oof_preds = {name: np.zeros(n_samples, dtype=np.float64) for name in model_names}
    bench_preds_lists = {name: [] for name in model_names}

    unique_folds = np.sort(np.unique(folds))
    for f in unique_folds:
        tr_idx = (folds != f)
        val_idx = (folds == f)

        c_tr = c_oof[tr_idx]
        r_tr = r36_oof[tr_idx]
        c_val = c_oof[val_idx]

        for (est, ctype), name in zip(estimators, model_names):
            model = ConfidenceAmplitudeModel(estimator=est, curve_type=ctype, n_bins=5, shrinkage_tau=50.0)
            model.fit(c_tr, r_tr)

            oof_preds[name][val_idx] = model.predict(c_val)
            bench_preds_lists[name].append(model.predict(c_bench))

    bench_preds = {name: np.mean(bench_preds_lists[name], axis=0) for name in model_names}

    print("  --- Nested OOF Amplitude Model Performance ---")
    for name in model_names:
        preds = oof_preds[name]
        rmse = float(np.sqrt(np.mean((abs_r36_oof - preds) ** 2)))
        mae = float(np.mean(np.abs(abs_r36_oof - preds)))
        r = float(np.corrcoef(abs_r36_oof, preds)[0, 1]) if np.std(preds) > 1e-8 else 0.0
        print(f"  [{name:25s}] RMSE={rmse:.4f}, MAE={mae:.4f}, r={r:+.4f}, mean={np.mean(preds):.4f}")

    # Save CSV
    df_amp = pd.DataFrame({'mutation_id': mutation_ids_oof, 'abs_r36_true': abs_r36_oof, 'confidence_oof': c_oof})
    for name in model_names:
        df_amp[name] = oof_preds[name]
    out_csv = ROOT / "results/stage40/stage40_amplitude_predictions.csv"
    df_amp.to_csv(out_csv, index=False)

    out_npz = ROOT / "results/stage40/stage40_amplitude_predictions.npz"
    np.savez_compressed(
        out_npz,
        oof_preds=oof_preds,
        bench_preds=bench_preds,
        model_names=model_names,
    )
    print(f"\n  Saved: {out_csv}")
    print(f"  Saved: {out_npz}\n" + "=" * 70)
    return {
        'oof_preds': oof_preds,
        'bench_preds': bench_preds,
        'model_names': model_names,
    }


if __name__ == "__main__":
    train_confidence_amplitude_models()
