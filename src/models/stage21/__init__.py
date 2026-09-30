"""
Stage 21 Models Package
=======================
Frozen Pairwise Correction Validation + Cross-Fold Calibrated Error Field.
"""

from src.models.stage21.frozen_pairwise_engine import (
    PairwiseCorrectionModel,
    FrozenStage21Predictor,
    Stage21SafetyGate
)

from src.models.stage21.relative_encoder import (
    SiameseMutationEncoder,
    compute_pairwise_loss
)

from src.models.stage21.negative_controls import (
    generate_shuffled_pairwise_correction,
    generate_matched_random_correction,
    generate_absolute_residual_correction
)

from src.models.stage21.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    compute_error_concentration,
    run_complex_level_analysis
)

__all__ = [
    "PairwiseCorrectionModel",
    "FrozenStage21Predictor",
    "Stage21SafetyGate",
    "SiameseMutationEncoder",
    "compute_pairwise_loss",
    "generate_shuffled_pairwise_correction",
    "generate_matched_random_correction",
    "generate_absolute_residual_correction",
    "run_paired_bootstrap",
    "run_permutation_test",
    "compute_error_concentration",
    "run_complex_level_analysis"
]
