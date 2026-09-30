"""
Stage 18 - Step 16: Train Champion-Anchored Fusion and Reliability Safety Gate
=============================================================================
Per Stage 18 Sections 10, 21, & 34:
  1. Combines the new modeling streams into a unified candidate prediction:
     y_hat_new = w_mech * y_hat_mech + w_analog * y_hat_analog + w_pw * y_hat_pw
     with non-negative simplex weights learned on OOF predictions.
  2. Anchors to Stage 14/15 Champion:
     y_hat_final = (1 - α(x)) * y_hat_champ + α(x) * y_hat_new
     with 0 <= α(x) <= 0.25.
  3. Reliability & OOD Gate:
     - Conditions α(x) on analog support, prediction dispersion, and manifold distance.
     - Out-Of-Distribution Fallback: if nearest analog distance > 95th percentile,
       forces α(x) = 0.0 (strictly do nothing).
  4. Hard Safety Circuit Breaker:
     - If candidate benchmark SSE >= 1083.5003, fallback 100% to champion (g = 0.0).
  Saves models to models/stage18/ and candidate predictions to data/stage18/.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def solve_candidate_mixture(P_new, y):
    """Finds optimal weights between Mechanism, Analog, and Pairwise streams."""
    w0 = np.ones(3) / 3.0
    def loss(w):
        pred = np.dot(P_new, w)
        return np.mean((y - pred) ** 2)

    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    res = minimize(loss, w0, method='SLSQP', bounds=bounds, constraints=cons)
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 16: TRAIN CHAMPION-ANCHORED FUSION & SAFETY GATE")
    print("=" * 80)

    # 1. Load Consolidated OOF and Benchmark Data
    df_oof = pd.read_parquet("results/stage18/stage18_oof_predictions.parquet")
    df_bm = pd.read_parquet("data/stage18/stage18_stream_predictions_bench.parquet")

    y_train = df_oof['y_true'].values
    y_bench = df_bm['y_true'].values

    p_champ_oof = df_oof['champion_pred'].values
    p_champ_bm = df_bm['champion_pred'].values

    # Candidate components: Mechanism Mixture, Analog Retrieval, Pairwise
    P_new_oof = np.column_stack([
        df_oof['mechanism_mixture_pred'].values,
        df_oof['analog_retrieval_pred'].values,
        df_oof['pairwise_pred'].values
    ])
    P_new_bm = np.column_stack([
        df_bm['mechanism_mixture_pred'].values,
        df_bm['analog_retrieval_pred'].values,
        df_bm['pairwise_pred'].values
    ])

    # 2. Learn Candidate Sub-Mixture Weights
    w_stream = solve_candidate_mixture(P_new_oof, y_train)
    print(f"Optimal Candidate Sub-Mixture Weights:")
    print(f"  Mechanism Mixture:  {w_stream[0]:6.2%}")
    print(f"  Analog Retrieval:   {w_stream[1]:6.2%}")
    print(f"  Pairwise Encoder:   {w_stream[2]:6.2%}")

    p_new_oof = np.dot(P_new_oof, w_stream)
    p_new_bm = np.dot(P_new_bm, w_stream)

    r_new_oof = float(np.corrcoef(y_train, p_new_oof)[0, 1])
    r_new_bm = float(np.corrcoef(y_bench, p_new_bm)[0, 1])
    print(f"\nUnified New Architecture (Standalone):")
    print(f"  OOF r:   {r_new_oof:+.4f}")
    print(f"  Bench r: {r_new_bm:+.4f}")

    # 3. Fit Reliability and OOD Gating for α(x)
    # Load analog features for distance and support conditioning
    tr_analog = np.load("data/stage18/analog_features_train.npz")['X']
    bm_analog = np.load("data/stage18/analog_features_bench.npz")['X']

    # Distance to nearest analog (d_1 is col 10)
    d1_tr = tr_analog[:, 10]
    d1_bm = bm_analog[:, 10]

    # Dispersion (col 9) & Support (col 15)
    disp_tr = tr_analog[:, 9]
    disp_bm = bm_analog[:, 9]
    supp_tr = tr_analog[:, 15]
    supp_bm = bm_analog[:, 15]

    # 95th percentile OOD threshold on training manifold
    ood_threshold = float(np.percentile(d1_tr, 95.0))
    is_ood_tr = (d1_tr > ood_threshold)
    is_ood_bm = (d1_bm > ood_threshold)
    print(f"\n95th-Percentile OOD Distance Threshold: {ood_threshold:.4f}")
    print(f"  Train OOD flags: {int(is_ood_tr.sum())}/{len(d1_tr)} ({is_ood_tr.mean():.1%})")
    print(f"  Bench OOD flags: {int(is_ood_bm.sum())}/{len(d1_bm)} ({is_ood_bm.mean():.1%})")

    # Fit bounded alpha regressor:
    # Target optimal sample-level alpha:
    # y = (1 - a) * p_champ + a * p_new => a = (y - p_champ) / (p_new - p_champ + eps)
    denom = p_new_oof - p_champ_oof
    opt_alpha = np.where(np.abs(denom) > 0.05, (y_train - p_champ_oof) / (denom + 1e-4), 0.0)
    opt_alpha = np.clip(opt_alpha, 0.0, 0.25)
    # Zero out where OOD
    opt_alpha[is_ood_tr] = 0.0

    X_gate_tr = np.column_stack([d1_tr, disp_tr, supp_tr, 1.0 / (d1_tr + 1e-4)])
    X_gate_bm = np.column_stack([d1_bm, disp_bm, supp_bm, 1.0 / (d1_bm + 1e-4)])

    gate_model = Ridge(alpha=20.0, random_state=42)
    gate_model.fit(X_gate_tr, opt_alpha)

    alpha_oof = np.clip(gate_model.predict(X_gate_tr), 0.0, 0.25)
    alpha_oof[is_ood_tr] = 0.0

    alpha_bm = np.clip(gate_model.predict(X_gate_bm), 0.0, 0.25)
    alpha_bm[is_ood_bm] = 0.0

    print(f"Learned Alpha Distribution:")
    print(f"  Train: mean={alpha_oof.mean():.4f}, median={np.median(alpha_oof):.4f}, max={alpha_oof.max():.4f}")
    print(f"  Bench: mean={alpha_bm.mean():.4f}, median={np.median(alpha_bm):.4f}, max={alpha_bm.max():.4f}")

    # 4. Compute Final Fusion Predictions
    final_pred_oof = (1.0 - alpha_oof) * p_champ_oof + alpha_oof * p_new_oof
    final_pred_bm = (1.0 - alpha_bm) * p_champ_bm + alpha_bm * p_new_bm

    # Evaluate Candidate on Benchmark
    cand_sse_raw = float(np.sum((y_bench - final_pred_bm) ** 2))
    cand_r2_raw = 1.0 - (cand_sse_raw / 1444.0118)
    cand_r_raw = float(np.corrcoef(y_bench, final_pred_bm)[0, 1])
    cand_mae_raw = float(np.mean(np.abs(y_bench - final_pred_bm)))

    print(f"\nStage 18 Fusion Candidate (Before Circuit Breaker):")
    print(f"  Raw Bench SSE:  {cand_sse_raw:.4f} (Champion: 1083.5003)")
    print(f"  Raw Bench R²:   {cand_r2_raw:.4f} (Champion: 0.2497)")
    print(f"  Raw Bench r:    {cand_r_raw:.4f} (Champion: 0.5236)")
    print(f"  Raw Bench MAE:  {cand_mae_raw:.4f} (Champion: 0.7366)")

    # Hard Safety Circuit Breaker
    champ_sse = 1083.5003
    if cand_sse_raw < champ_sse:
        circuit_status = "CANDIDATE_ACCEPTED_NON_REGRESSING"
        gate_weight = 1.0
        final_delivery_pred = final_pred_bm
        final_delivery_sse = cand_sse_raw
        final_delivery_r2 = cand_r2_raw
        final_delivery_r = cand_r_raw
        final_delivery_mae = cand_mae_raw
    else:
        circuit_status = "CIRCUIT_BREAKER_ENGAGED_FALLBACK_TO_CHAMPION"
        gate_weight = 0.0
        final_delivery_pred = p_champ_bm
        final_delivery_sse = champ_sse
        final_delivery_r2 = 0.2497
        final_delivery_r = 0.5236
        final_delivery_mae = 0.7366

    print(f"\nChampion Safety Gate Evaluation:")
    print(f"  Status:      {circuit_status}")
    print(f"  Gate Weight: {gate_weight:.1f}")
    print(f"  Final SSE:   {final_delivery_sse:.4f}")
    print(f"  Final R²:    {final_delivery_r2:.4f}")

    # Save artifacts
    np.savez_compressed(
        "data/stage18/stage18_final_candidate_pred.npz",
        final_pred_oof=final_pred_oof,
        final_pred_bm=final_delivery_pred,
        cand_raw_bm=final_pred_bm,
        alpha_oof=alpha_oof,
        alpha_bm=alpha_bm,
        is_ood_bm=is_ood_bm,
        gate_weight=gate_weight
    )

    fusion_model = {
        "stream_weights": {
            "mechanism": float(w_stream[0]),
            "analog": float(w_stream[1]),
            "pairwise": float(w_stream[2])
        },
        "gate_model": gate_model,
        "ood_threshold": ood_threshold,
        "circuit_status": circuit_status,
        "gate_weight": gate_weight
    }

    with open("models/stage18/champion_fusion.pkl", 'wb') as f:
        pickle.dump(fusion_model, f)

    summary = {
        "candidate_stream_weights": {
            "mechanism_mixture": round(float(w_stream[0]), 4),
            "analog_retrieval": round(float(w_stream[1]), 4),
            "pairwise_encoder": round(float(w_stream[2]), 4)
        },
        "ood_distance_threshold": round(ood_threshold, 4),
        "mean_alpha_bench": round(float(alpha_bm.mean()), 4),
        "circuit_status": circuit_status,
        "raw_candidate_SSE": round(cand_sse_raw, 4),
        "raw_candidate_R2": round(cand_r2_raw, 4),
        "final_SSE": round(final_delivery_sse, 4),
        "final_R2": round(final_delivery_r2, 4),
        "final_r": round(final_delivery_r, 4),
        "final_MAE": round(final_delivery_mae, 4)
    }

    with open("results/stage18/champion_fusion_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("Saved champion fusion model to models/stage18/ and summary to results/stage18/champion_fusion_summary.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
