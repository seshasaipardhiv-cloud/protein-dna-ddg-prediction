"""
Stage 41 - Engine Unit Tests
Tests mathematical operations, metrics, candidate reconstructions, and stacking logic.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage41 import (
    BENCHMARK_N, BENCHMARK_SST, STAGE36_CHAMPION,
    compute_capital_r2, compute_metrics
)
from src.models.stage41.historical_candidate import (
    load_benchmark_ground_truth,
    reconstruct_candidate_s37_unconstrained,
    reconstruct_candidate_s37_grid_tuned,
)
from src.models.stage41.residual_stack import compute_oof_orthogonality, SingleCandidateStacker
from src.models.stage41.constrained_stack import ConstrainedMultiCandidateStacker
from src.models.stage41.statistics import run_paired_bootstrap, run_paired_permutation

def test_benchmark_constants_and_shapes():
    bm = load_benchmark_ground_truth()
    assert len(bm["y_true"]) == BENCHMARK_N == 976
    assert len(np.unique(bm["complex_ids"])) == 93
    sst = np.sum((bm["y_true"] - np.mean(bm["y_true"])) ** 2)
    assert abs(sst - BENCHMARK_SST) < 1e-3

def test_stage36_champion_metrics():
    bm = load_benchmark_ground_truth()
    m = compute_metrics(bm["y_true"], bm["y_s36"])
    assert abs(m["r2"] - STAGE36_CHAMPION["R2"]) < 1e-5
    assert abs(m["sse"] - STAGE36_CHAMPION["SSE"]) < 1e-3

def test_exact_reconstruction_candidate_1():
    c1 = reconstruct_candidate_s37_unconstrained()
    # Line 21 in stage37_placebo_results.csv is 0.27804763
    assert abs(c1["metrics"]["r2"] - 0.27804763) < 1e-6
    assert abs(c1["metrics"]["sse"] - 1042.507742) < 1e-3

def test_exact_reconstruction_candidate_2():
    c2 = reconstruct_candidate_s37_grid_tuned()
    # Line 684 in stage37_alpha_surface.csv is 0.279265
    assert abs(c2["metrics"]["r2"] - 0.279265) < 1e-4
    assert abs(c2["metrics"]["sse"] - 1040.7502) < 1e-2

def test_single_candidate_stacker_bounded():
    rng = np.random.RandomState(42)
    c = rng.normal(0, 1, 500)
    e = 0.5 * c + rng.normal(0, 0.2, 500)
    
    stacker = SingleCandidateStacker(model_type="bounded_scalar", max_alpha=0.10)
    stacker.fit(c, e)
    assert stacker.alpha_ <= 0.10
    assert stacker.alpha_ >= -0.10

def test_constrained_multi_stacker():
    rng = np.random.RandomState(42)
    C = rng.normal(0, 1, (500, 2))
    e = 0.3 * C[:, 0] + 0.2 * C[:, 1] + rng.normal(0, 0.1, 500)
    
    stacker = ConstrainedMultiCandidateStacker(method="bounded_lbfgs", max_beta=0.10)
    stacker.fit(C, e)
    assert len(stacker.beta_) == 2
    assert (np.abs(stacker.beta_) <= 0.10 + 1e-6).all()

def test_statistics_bootstrap_permutation():
    rng = np.random.RandomState(42)
    y_true = rng.normal(0, 1, 100)
    y_base = y_true + rng.normal(0, 1, 100)
    y_cand = y_true + rng.normal(0, 0.8, 100) # strictly better
    
    boot = run_paired_bootstrap(y_true, y_base, y_cand, n_replicates=50, seed=42)
    assert "ci_95_delta_r2" in boot
    perm = run_paired_permutation(y_true, y_base, y_cand, n_permutations=100, seed=42)
    assert perm["p_value"] < 0.05
