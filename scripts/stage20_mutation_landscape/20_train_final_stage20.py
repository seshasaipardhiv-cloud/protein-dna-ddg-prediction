"""
Stage 20 - Step 20: Train Final Stage 20 Integration & Reliability Gate
=======================================================================
Integrates Two-Head System:
  - Head A: Absolute calibrated landscape prediction
  - Head B: Champion error correction field r_hat
Learns reliability gating parameter alpha in [0, 0.20] on training OOF.
Configures Champion Safety Gate circuit breaker for benchmark deployment.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.champion_error_field import TwoHeadStage20Model, ChampionSafetyGate

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 20: TRAIN FINAL STAGE 20 INTEGRATION")
    print("=" * 80)

    # 1. Load data
    df_champ_oof = pd.read_parquet("results/stage20/base/stage14_champion_oof.parquet")
    df_champ_bench = pd.read_parquet("results/stage20/base/stage14_champion_bench.parquet")

    y_true_tr = df_champ_oof['y_true'].values if 'y_true' in df_champ_oof.columns else df_champ_oof['target'].values
    y_champ_oof = df_champ_oof['stage14_final_pred'].values if 'stage14_final_pred' in df_champ_oof.columns else df_champ_oof['y_pred'].values
    y_champ_bench = df_champ_bench['stage14_final_pred'].values if 'stage14_final_pred' in df_champ_bench.columns else df_champ_bench['y_pred'].values

    data_field = np.load("data/stage20/error_field_predictions.npz")
    r_hat_oof = data_field['oof_r_hat']
    r_hat_bench = data_field['bench_r_hat']

    data_x_tr = np.load("data/stage20/mutation_state_train.npz")['X']
    data_x_bm = np.load("data/stage20/mutation_state_bench.npz")['X']
    novelty_tr = data_x_tr[:, 76]
    novelty_bm = data_x_bm[:, 76]

    # 2. Learn optimal alpha on training OOF via bounded minimization
    def sse_objective(a):
        y_pred = y_champ_oof + a * r_hat_oof
        return float(np.sum((y_true_tr - y_pred) ** 2))

    res = minimize_scalar(sse_objective, bounds=(0.0, 0.20), method='bounded')
    opt_alpha = float(res.x)

    sse_champ_oof = float(np.sum((y_true_tr - y_champ_oof) ** 2))
    sse_cand_oof = float(res.fun)
    print(f"Champion OOF SSE  : {sse_champ_oof:.4f}")
    print(f"Optimal Alpha     : {opt_alpha:.4f}")
    print(f"Candidate OOF SSE : {sse_cand_oof:.4f} (Delta: {sse_cand_oof - sse_champ_oof:+.4f})")

    # 3. Two-head final candidate predictions
    two_head = TwoHeadStage20Model(base_alpha=opt_alpha, max_alpha=0.20, gating_mode='constant')
    cand_oof = two_head.predict_final(y_champ_oof, r_hat_oof)
    cand_bench = two_head.predict_final(y_champ_bench, r_hat_bench)

    # 4. Save predictions
    np.savez_compressed(
        "data/stage20/stage20_final_candidate_pred.npz",
        cand_oof=cand_oof,
        cand_bench=cand_bench,
        r_hat_bench=r_hat_bench,
        opt_alpha=opt_alpha
    )

    summary = {
        "opt_alpha": opt_alpha,
        "sse_champ_oof": sse_champ_oof,
        "sse_cand_oof": sse_cand_oof,
        "delta_sse_oof": sse_cand_oof - sse_champ_oof
    }
    with open("results/stage20/stage20_final_model_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Final Stage 20 integration model successfully fitted.")
    print("=" * 80)

if __name__ == "__main__":
    main()
