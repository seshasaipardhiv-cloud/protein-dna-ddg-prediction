"""
Stage 22 Models Package
=======================
Adaptive Pairwise Correction Field + Contextual Shrinkage + Orthogonal Residual Learning.
"""

from src.models.stage22.adaptive_alpha_engine import (
    ContextualAlphaGate,
    TwoStageShrinkageModel,
    AdaptiveStage22Predictor,
    Stage22SafetyGate
)

from src.models.stage22.orthogonal_residual_engine import (
    Orthogonalizer,
    OrthogonalResidualModel
)

from src.models.stage22.negative_controls import (
    generate_random_alpha,
    generate_shuffled_alpha,
    generate_random_pairwise_correction,
    generate_wrong_neighbor_correction
)

from src.models.stage22.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    compute_error_concentration,
    run_complex_level_analysis
)

__all__ = [
    "ContextualAlphaGate",
    "TwoStageShrinkageModel",
    "AdaptiveStage22Predictor",
    "Stage22SafetyGate",
    "Orthogonalizer",
    "OrthogonalResidualModel",
    "generate_random_alpha",
    "generate_shuffled_alpha",
    "generate_random_pairwise_correction",
    "generate_wrong_neighbor_correction",
    "run_paired_bootstrap",
    "run_permutation_test",
    "compute_error_concentration",
    "run_complex_level_analysis"
]
