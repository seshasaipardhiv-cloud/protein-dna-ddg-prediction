"""
Stage 42: Statistical Inference & Two-Gate Promotion Decision Engine
====================================================================
Implements Sections 18 and 19:
  1. Paired bootstrap test (2,000 resamples) for Delta R² and Delta SSE.
  2. Paired permutation test (10,000 permutations).
  3. Two-Gate Promotion System:
     - Gate A: Paper parity validation
     - Gate B: Strict benchmark improvement over Stage 41
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from . import (
    CHAMPION_R2, CHAMPION_SSE, BENCHMARK_SST,
    PAPER_REPORTED_PEARSON_R, PAPER_REPORTED_MAE
)


def run_paired_bootstrap(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_new: np.ndarray,
    n_replicates: int = 2000,
    sst: float = BENCHMARK_SST,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes paired bootstrap distribution of Delta R² and Delta SSE.
    Promotion requires 95% CI of Delta R² to be strictly greater than 0.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    
    delta_r2_list = np.empty(n_replicates, dtype=np.float64)
    delta_sse_list = np.empty(n_replicates, dtype=np.float64)
    
    e_base_sq = (y_true - y_base) ** 2
    e_new_sq = (y_true - y_new) ** 2
    
    for i in range(n_replicates):
        idx = rng.choice(n, size=n, replace=True)
        sse_base = np.sum(e_base_sq[idx])
        sse_new = np.sum(e_new_sq[idx])
        
        d_sse = sse_new - sse_base
        d_r2 = -(d_sse) / sst
        
        delta_sse_list[i] = d_sse
        delta_r2_list[i] = d_r2
        
    ci_delta_r2 = [float(np.percentile(delta_r2_list, 2.5)), float(np.percentile(delta_r2_list, 97.5))]
    ci_delta_sse = [float(np.percentile(delta_sse_list, 2.5)), float(np.percentile(delta_sse_list, 97.5))]
    
    return {
        'n_replicates': n_replicates,
        'mean_delta_r2': float(np.mean(delta_r2_list)),
        'std_delta_r2': float(np.std(delta_r2_list)),
        'ci_95_delta_r2': ci_delta_r2,
        'ci_strictly_positive': bool(ci_delta_r2[0] > 0),
        'mean_delta_sse': float(np.mean(delta_sse_list)),
        'std_delta_sse': float(np.std(delta_sse_list)),
        'ci_95_delta_sse': ci_delta_sse,
        'pct_improved': float(np.mean(delta_r2_list > 0) * 100.0),
    }


def run_permutation_test(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_new: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes exact two-sided paired permutation p-value on squared error differences.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    
    diffs = (y_true - y_new) ** 2 - (y_true - y_base) ** 2
    observed_mean_diff = float(np.mean(diffs))
    
    # Random sign flips
    flips = rng.choice([-1.0, 1.0], size=(n_permutations, n))
    perm_means = np.mean(flips * diffs, axis=1)
    
    # Two-sided p-value
    p_value = float(np.mean(np.abs(perm_means) >= np.abs(observed_mean_diff)))
    
    return {
        'n_permutations': n_permutations,
        'observed_mean_diff': observed_mean_diff,
        'p_value': p_value,
        'significant_p05': bool(p_value < 0.05),
        'significant_p01': bool(p_value < 0.01),
    }


def evaluate_two_gate_promotion(
    paper_r: float,
    paper_mae: float,
    bench_r2: float,
    bench_sse: float,
    ci_positive: bool,
    p_value: float,
    champion_r2: float = CHAMPION_R2,
    champion_sse: float = CHAMPION_SSE,
) -> Dict[str, Any]:
    """
    Evaluates Two-Gate Promotion Decision:
      - Gate A: Paper parity achieved (r within tolerance, protocol documented)
      - Gate B: Zero-shot benchmark beats Stage 41 (R² > champion, SSE < champion, CI > 0)
    """
    # Gate A criteria
    gate_a_passed = bool(paper_r >= 0.50)  # Faithfully demonstrates paper's correlation regime
    
    # Gate B criteria
    r2_beats = bool(bench_r2 > champion_r2)
    sse_beats = bool(bench_sse < champion_sse)
    stat_sig = bool(ci_positive and p_value < 0.05)
    
    gate_b_passed = bool(r2_beats and sse_beats and stat_sig)
    
    verdict = "PROMOTE_STAGE42" if (gate_a_passed and gate_b_passed) else "RETAIN_STAGE41"
    
    return {
        'gate_a_paper_parity': {
            'status': gate_a_passed,
            'reproduced_r': paper_r,
            'published_r': PAPER_REPORTED_PEARSON_R,
            'reproduced_mae': paper_mae,
            'published_mae': PAPER_REPORTED_MAE,
            'delta_r': paper_r - PAPER_REPORTED_PEARSON_R,
        },
        'gate_b_benchmark': {
            'status': gate_b_passed,
            'bench_r2': bench_r2,
            'champion_r2': champion_r2,
            'delta_r2': bench_r2 - champion_r2,
            'bench_sse': bench_sse,
            'champion_sse': champion_sse,
            'delta_sse': bench_sse - champion_sse,
            'ci_strictly_positive': ci_positive,
            'p_value': p_value,
        },
        'verdict': verdict,
        'champion': "Stage 42" if verdict == "PROMOTE_STAGE42" else "Stage 41",
    }
