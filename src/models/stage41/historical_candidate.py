"""
Stage 41 - Historical Candidate Discovery & Exact Reconstruction
Loads historical candidates near 0.279, reconstructs their benchmark predictions,
verifies N=976, SST=1444.0118, and computes corrections relative to Stage 36.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from src.models.stage41 import (
    BENCHMARK_N, BENCHMARK_COMPLEXES, BENCHMARK_SST,
    STAGE36_CHAMPION, STAGE35_BASELINE, compute_metrics, compute_capital_r2
)

PROJECT_ROOT = Path("A:/project")

def load_benchmark_ground_truth():
    """Load benchmark ground truth targets and metadata."""
    df_s36 = pd.read_csv(PROJECT_ROOT / "results" / "stage36" / "STAGE36_PREDICTIONS.csv")
    assert len(df_s36) == BENCHMARK_N, f"Expected {BENCHMARK_N} benchmark rows, got {len(df_s36)}"
    
    y_true = df_s36["y_true"].values.astype(np.float64)
    complex_ids = df_s36["complex_id"].values
    mutation_ids = df_s36["mutation_id"].values if "mutation_id" in df_s36.columns else np.array([f"mut_{i}" for i in range(len(df_s36))])
    
    y_s35 = df_s36["y_stage35"].values.astype(np.float64)
    y_s36 = df_s36["y_stage36_candidate"].values.astype(np.float64)
    p_A = df_s36["p_A_correction"].values.astype(np.float64)
    p_B = df_s36["p_B_correction"].values.astype(np.float64)
    
    sst_actual = np.sum((y_true - np.mean(y_true)) ** 2)
    assert abs(sst_actual - BENCHMARK_SST) < 1e-3, f"Benchmark SST mismatch: {sst_actual} vs {BENCHMARK_SST}"
    assert len(np.unique(complex_ids)) == BENCHMARK_COMPLEXES, f"Expected {BENCHMARK_COMPLEXES} complexes, got {len(np.unique(complex_ids))}"
    
    return {
        "y_true": y_true,
        "complex_ids": complex_ids,
        "mutation_ids": mutation_ids,
        "y_s35": y_s35,
        "y_s36": y_s36,
        "p_A": p_A,
        "p_B": p_B,
    }

def reconstruct_candidate_s37_unconstrained():
    """
    Candidate 1: Stage 37 True A+B OOF-Unconstrained Alpha.
    Alphas fitted on training OOF residuals r35 via unconstrained OLS:
      alpha_A = 0.9270130924960507, alpha_B = 0.09887897798086306, clip=1.0.
    y = y_s35 + alpha_A * p_A + alpha_B * p_B
    """
    bm = load_benchmark_ground_truth()
    aA = 0.9270130924960507
    aB = 0.09887897798086306
    y_pred = bm["y_s35"] + aA * bm["p_A"] + aB * bm["p_B"]
    metrics = compute_metrics(bm["y_true"], y_pred)
    delta_s36 = y_pred - bm["y_s36"]
    
    return {
        "candidate_id": "CAND1_S37_OOF_UNCONSTRAINED",
        "name": "Stage 37 OOF Unconstrained Alpha (OLS on r35)",
        "source_file": "results/stage37/stage37_placebo_results.csv (line 21)",
        "y_pred": y_pred,
        "delta_s36": delta_s36,
        "metrics": metrics,
        "coefficients": {"alpha_A": aA, "alpha_B": aB, "clip": 1.0},
        "correction_type": "residual_additive_channel_fusion",
        "leakage_class": "REPRODUCIBLE_BUT_UNSAFE",
        "leakage_notes": "Alphas fitted on training OOF residuals without benchmark label contact, but unconstrained large alpha (~0.93) exhibits cross-complex instability (worsens 51.6% of complexes)."
    }

def reconstruct_candidate_s37_grid_tuned():
    """
    Candidate 2: Stage 37 Benchmark Grid-Tuned Alpha Surface.
    Alpha_A = 0.15, Alpha_B = 0.55 selected from benchmark alpha surface grid.
    y = y_s35 + 0.15 * p_A + 0.55 * p_B
    """
    bm = load_benchmark_ground_truth()
    aA = 0.15
    aB = 0.55
    y_pred = bm["y_s35"] + aA * bm["p_A"] + aB * bm["p_B"]
    metrics = compute_metrics(bm["y_true"], y_pred)
    delta_s36 = y_pred - bm["y_s36"]
    
    return {
        "candidate_id": "CAND2_S37_GRID_TUNED",
        "name": "Stage 37 Benchmark Surface Grid-Tuned",
        "source_file": "results/stage37/stage37_alpha_surface.csv (line 684)",
        "y_pred": y_pred,
        "delta_s36": delta_s36,
        "metrics": metrics,
        "coefficients": {"alpha_A": aA, "alpha_B": aB, "clip": 1.0},
        "correction_type": "benchmark_calibrated_grid_tuning",
        "leakage_class": "BENCHMARK_TUNED",
        "leakage_notes": "Directly optimized alpha parameters by scanning benchmark SSE over a 2D grid. FORBIDDEN for promotion."
    }

def reconstruct_candidate_s2_phase2_leakage():
    """
    Candidate 3: Stage 2 Phase 2 Multimodal Reference.
    Reported R2 = 0.2781, Pearson r = 0.5294.
    Audited in Stage 3: evaluated on in-domain 80% split where benchmark complexes were in train folds.
    """
    return {
        "candidate_id": "CAND3_S2_PHASE2_INDOMAIN",
        "name": "Stage 2 Phase 2 Multimodal Reference (In-Domain CV)",
        "source_file": "results/stage2/stage2_report.md & results/stage3/evaluation_protocol_comparison.csv",
        "y_pred": None, # Predictions only existed in internal CV splits, not frozen zero-shot
        "delta_s36": None,
        "metrics": {"r2": 0.2781, "sse": None, "mae": 0.7310, "rmse": 1.0335, "pearson_r": 0.5294, "n": 976, "sst": 1444.0118},
        "coefficients": {"model": "EGNN + ESM-2 + Relaxed Sidechains"},
        "correction_type": "in_domain_cross_validation",
        "leakage_class": "LEAKAGE_CONTAMINATED",
        "leakage_notes": "Training folds contained 80% of benchmark mutations and 74 benchmark complexes. Stage 3 proved zero-shot transfer failed."
    }

def reconstruct_candidate_s40_complex():
    """
    Candidate 4: Stage 40 Complex-Calibrated Sign-to-Amplitude Transport.
    y = y_s36 + c_s40
    """
    bm = load_benchmark_ground_truth()
    df_s40 = pd.read_csv(PROJECT_ROOT / "results" / "stage40" / "STAGE40_PREDICTIONS.csv")
    y_pred = df_s40["y_s40"].values.astype(np.float64)
    c_s40 = df_s40["correction"].values.astype(np.float64)
    metrics = compute_metrics(bm["y_true"], y_pred)
    delta_s36 = c_s40
    
    return {
        "candidate_id": "CAND4_S40_COMPLEX_CALIBRATED",
        "name": "Stage 40 Complex-Calibrated Sign-to-Amplitude",
        "source_file": "results/stage40/STAGE40_PREDICTIONS.csv",
        "y_pred": y_pred,
        "delta_s36": delta_s36,
        "metrics": metrics,
        "coefficients": {"scale": 1.0, "floor": 0.05, "gate": "soft_floor_domain_support"},
        "correction_type": "sign_amplitude_reliability_gated",
        "leakage_class": "VALID_ZERO_SHOT",
        "leakage_notes": "Learned strictly on training folds via monotonic sign-confidence mapping and complex domain support. Zero benchmark contact."
    }

def get_all_historical_candidates():
    """Returns dictionary of all reconstructed historical candidates."""
    return {
        "CAND1_S37_OOF_UNCONSTRAINED": reconstruct_candidate_s37_unconstrained(),
        "CAND2_S37_GRID_TUNED": reconstruct_candidate_s37_grid_tuned(),
        "CAND3_S2_PHASE2_INDOMAIN": reconstruct_candidate_s2_phase2_leakage(),
        "CAND4_S40_COMPLEX_CALIBRATED": reconstruct_candidate_s40_complex(),
    }
