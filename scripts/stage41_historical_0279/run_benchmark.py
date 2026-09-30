"""
Stage 41 - Benchmark Evaluation & Final Prediction Generation
Evaluates Stage 41 on the frozen 976 benchmark set.
Outputs results/stage41/STAGE41_PREDICTIONS.csv and STAGE41_FROZEN_CONFIG.json.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage41 import (
    BENCHMARK_N, BENCHMARK_SST, STAGE36_CHAMPION, STAGE40_CANDIDATE,
    compute_metrics
)
from src.models.stage41.inference import Stage41Model
from src.models.stage41.constrained_stack import ConstrainedMultiCandidateStacker

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_benchmark_evaluation():
    data = np.load(OUTPUT_DIR / "stage41_candidate_matrices.npz", allow_pickle=True)
    e36_oof = data["e36_oof"]
    C_oof = data["C_oof"] # [c1_oof, c40_oof]
    
    y_true_bm = data["y_true_bm"]
    y_s36_bm = data["y_s36_bm"]
    complex_ids_bm = data["complex_ids_bm"]
    C_bm = data["C_bm"] # [c1_bm, c40_bm]
    c1_bm = data["c1_bm"]
    c40_bm = data["c40_bm"]

    # 1. Fit Multi-Candidate Stacker strictly on Training OOF with |beta| <= 0.10
    stacker = ConstrainedMultiCandidateStacker(method="bounded_lbfgs", max_beta=0.10)
    stacker.fit(C_oof, e36_oof)
    betas = stacker.beta_
    print(f"OOF-Learned Stacking Betas (|beta| <= 0.10): {betas}")

    # Build Stage 41 Model
    stage41_model = Stage41Model(beta_vector=betas, candidate_names=["c_s37_unconstrained", "c_s40_complex_calibrated"])
    eval_res = stage41_model.evaluate_benchmark(y_true_bm, y_s36_bm, C_bm, complex_ids=complex_ids_bm)

    y_stage41 = eval_res["y_pred"]
    tot_corr = eval_res["correction"]
    metrics = eval_res["metrics"]
    delta_s36 = eval_res["delta_vs_stage36"]
    stability = eval_res["stability"]
    complex_res = eval_res["complex_analysis"]

    print("=" * 70)
    print("STAGE 41 BENCHMARK EVALUATION RESULTS")
    print("=" * 70)
    print(f"Capital R²:        {metrics['r2']:.6f} (vs Stage 36: {STAGE36_CHAMPION['R2']:.6f}, Delta: {delta_s36['delta_r2']:+.6f})")
    print(f"SSE (kcal/mol)²:   {metrics['sse']:.4f} (vs Stage 36: {STAGE36_CHAMPION['SSE']:.4f}, Delta: {delta_s36['delta_sse']:+.4f})")
    print(f"MAE (kcal/mol):    {metrics['mae']:.4f} (Delta: {delta_s36['delta_mae']:+.4f})")
    print(f"RMSE (kcal/mol):   {metrics['rmse']:.4f} (Delta: {delta_s36['delta_rmse']:+.4f})")
    print(f"Pearson r:         {metrics['pearson_r']:.4f} (Delta: {delta_s36['delta_pearson_r']:+.4f})")
    print(f"Max |correction|:  {stability['max_abs_correction']:.4f}")
    print(f"Complexes Improved: {complex_res['improved_complexes']} / {complex_res['n_complexes']} ({complex_res['pct_improved']:.1f}%)")
    print(f"Median Delta SSE:  {complex_res['median_delta_sse']:+.4f}")
    print("=" * 70)

    # Load Stage 35 and Stage 40 predictions for reporting table
    df_s36 = pd.read_csv(PROJECT_ROOT / "results" / "stage36" / "STAGE36_PREDICTIONS.csv")
    y_s35 = df_s36["y_stage35"].values
    df_s40 = pd.read_csv(PROJECT_ROOT / "results" / "stage40" / "STAGE40_PREDICTIONS.csv")
    y_s40 = df_s40["y_s40"].values

    mutation_ids = df_s36["mutation_id"].values if "mutation_id" in df_s36.columns else np.array([f"mut_{i}" for i in range(len(df_s36))])

    df_out = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids_bm,
        "y_true": y_true_bm,
        "y_stage35": y_s35,
        "y_stage36": y_s36_bm,
        "y_stage40": y_s40,
        "y_stage41": y_stage41,
        "correction_s37": c1_bm,
        "correction_s40": c40_bm,
        "beta_s37": betas[0],
        "beta_s40": betas[1],
        "total_correction": tot_corr,
        "error_stage36": np.abs(y_true_bm - y_s36_bm),
        "error_stage41": np.abs(y_true_bm - y_stage41),
        "delta_abs_error": np.abs(y_true_bm - y_stage41) - np.abs(y_true_bm - y_s36_bm),
    })

    df_out.to_csv(OUTPUT_DIR / "STAGE41_PREDICTIONS.csv", index=False)
    print(f"Saved predictions to {OUTPUT_DIR / 'STAGE41_PREDICTIONS.csv'}")

    frozen_config = {
        "stage": "Stage41",
        "model_name": "Stage 41 Leakage-Safe Residual Stacking",
        "baseline_champion": "Stage 36 Physics Fusion",
        "stacking_method": "bounded_lbfgs",
        "max_beta_bound": 0.10,
        "candidate_channels": [
            {
                "name": "c_s37_unconstrained",
                "source": "Stage 37 OOF unconstrained residual correction",
                "learned_beta": float(betas[0]),
                "weight_formula": "beta * (0.907013 * p_A + 0.088879 * p_B)"
            },
            {
                "name": "c_s40_complex_calibrated",
                "source": "Stage 40 complex-calibrated sign-to-amplitude",
                "learned_beta": float(betas[1]),
                "weight_formula": "beta * c_s40"
            }
        ],
        "frozen_benchmark_results": {
            "R2": metrics["r2"],
            "SSE": metrics["sse"],
            "MAE": metrics["mae"],
            "RMSE": metrics["rmse"],
            "Pearson_r": metrics["pearson_r"],
            "delta_R2_vs_stage36": delta_s36["delta_r2"],
            "delta_SSE_vs_stage36": delta_s36["delta_sse"],
        },
        "stability_metrics": stability,
        "complex_summary": complex_res,
    }

    with open(OUTPUT_DIR / "STAGE41_FROZEN_CONFIG.json", "w") as f:
        json.dump(frozen_config, f, indent=2)

    return eval_res, frozen_config

if __name__ == "__main__":
    run_benchmark_evaluation()
