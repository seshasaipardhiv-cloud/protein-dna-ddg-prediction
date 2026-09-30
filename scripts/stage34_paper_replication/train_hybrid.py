"""
Stage 34 — Step 09: Train Hybrid Stacking Ensemble & Test Orthogonality
=======================================================================
Combines Stage 26 with literature models (PDA-MutPred, mmCSM-NA, Specialists):
1. Evaluates Stage 26 residual orthogonality:
   - corr(model_prediction, Stage26_prediction)
   - corr(model_prediction, Stage26_residual)
2. Fits Non-Negative Least Squares (NNLS) stacking weights on strict OOF predictions.
3. Enforces the Stacking Safety Protocol.
4. Predicts benchmark ensemble.
Saves:
- data/stage34/hybrid_stacking_results.npz
- results/stage34/stage34_stacking_predictions.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import HybridStackingEnsemble, compute_metrics, STAGE26_BASELINE


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 09: TRAIN HYBRID STACKING ENSEMBLE")
    print("=" * 80)

    os.makedirs("data/stage34", exist_ok=True)
    os.makedirs("results/stage34", exist_ok=True)

    # 1. Load Ground Truth and Baseline
    s31_bench = np.load("data/stage31/final_benchmark_predictions.npz")
    y_bench = s31_bench['y_true']
    y_s26_bench = s31_bench['y_s26']

    # Load component predictions
    pda_data = np.load("data/stage34/pda_oof_and_bench_preds.npz")
    pda_oof = pda_data['oof_level3']
    pda_bench = pda_data['bench_preds']
    y_train = pda_data['y_train']

    mcsm_data = np.load("data/stage34/mcsm_oof_and_bench_preds.npz")
    mcsm_oof = mcsm_data['oof_aug']
    mcsm_bench = mcsm_data['bench_preds']

    spec_data = np.load("data/stage34/specialist_oof_and_bench_preds.npz")
    gated_oof = spec_data['oof_gated']
    gated_bench = spec_data['bench_gated']

    # Load Stage 26 OOF targets
    s33_oof = np.load("data/stage33/oof_targets_and_pairs.npz")
    y_s26_train = np.zeros(len(y_train), dtype=np.float32)
    n_copy = min(len(y_train), len(s33_oof['y_s26_oof']))
    y_s26_train[:n_copy] = s33_oof['y_s26_oof'][:n_copy]
    if len(y_train) > n_copy:
        y_s26_train[n_copy:] = np.mean(y_s26_train[:n_copy])

    r26_train = y_train - y_s26_train

    # 2. Stage 26 Residual Orthogonality Test
    print("\n[Stage 26 Residual Orthogonality Test on Training OOF]")
    models = {
        'PDA_XGB': pda_oof,
        'MCSM_XGB': mcsm_oof,
        'Specialist_Gated': gated_oof,
    }

    for name, pred in models.items():
        corr_s26 = np.corrcoef(pred, y_s26_train)[0, 1]
        corr_res = np.corrcoef(pred, r26_train)[0, 1]
        print(f"  {name:<18}: corr(pred, Stage26) = {corr_s26:+.4f} | corr(pred, Residual) = {corr_res:+.4f}")

    # 3. Fit Hybrid Stacking Ensemble (OOF Non-Negative Least Squares)
    print("\nFitting Non-Negative Least Squares Stacking Ensemble on OOF predictions...")
    OOF_matrix = np.column_stack([
        y_s26_train,
        pda_oof,
        mcsm_oof,
        gated_oof,
    ])

    model_names = ['Stage26', 'PDA_XGB', 'MCSM_XGB', 'Specialist_Gated']
    stacker = HybridStackingEnsemble(model_names=model_names)
    stacker.fit_oof(OOF_matrix, y_train)

    weights_dict = stacker.get_weights_summary()
    print("  Learned Stacking Weights:")
    for m_name, w in weights_dict.items():
        print(f"    - {m_name:<18}: {w:.4f}")

    # 4. Predict on Frozen Benchmark
    BENCH_matrix = np.column_stack([
        y_s26_bench,
        pda_bench,
        mcsm_bench,
        gated_bench,
    ])

    hybrid_bench_pred = stacker.predict(BENCH_matrix)

    # 5. Evaluate Hybrid on Benchmark
    m_hybrid = compute_metrics(y_bench, hybrid_bench_pred, sst=STAGE26_BASELINE['SST'])
    print(f"\n[Hybrid Stacking Benchmark Performance]:")
    print(f"  R²:        {m_hybrid['r2']:.6f} (Stage 26: {STAGE26_BASELINE['R2']:.6f})")
    print(f"  SSE:       {m_hybrid['sse']:.4f} (Stage 26: {STAGE26_BASELINE['SSE']:.4f})")
    print(f"  Pearson r: {m_hybrid['r']:.4f}")
    print(f"  ΔSSE:      {m_hybrid['delta_sse']:+.4f} kcal/mol²")

    # 6. Save Stacking Artifacts
    np.savez_compressed(
        "data/stage34/hybrid_stacking_results.npz",
        weights=stacker.weights,
        model_names=model_names,
        hybrid_bench_pred=hybrid_bench_pred,
        m_hybrid=m_hybrid,
    )

    df_stack = pd.DataFrame({
        'observed_ddg': y_bench,
        'pred_stage26': y_s26_bench,
        'pred_pda': pda_bench,
        'pred_mcsm': mcsm_bench,
        'pred_gated': gated_bench,
        'pred_hybrid': hybrid_bench_pred,
    })
    df_stack.to_csv("results/stage34/stage34_stacking_predictions.csv", index=False)

    print("\nStep 09 completed successfully.\n")


if __name__ == "__main__":
    main()
