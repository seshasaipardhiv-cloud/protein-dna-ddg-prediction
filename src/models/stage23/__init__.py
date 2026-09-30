"""
Stage 23 Models Package
=======================
Exposes calibration models, orthogonal feature processing, negative controls,
and statistical testing modules for Stage 23.
"""

from .calibration_engine import (
    LinearGainCalibrator,
    MonotonicSplineCalibrator,
    IsotonicCalibrator,
    PiecewiseLinearCalibrator,
    LowCapacityGAMCalibrator,
    Bilinear2DCalibrator,
    Stage23SafetyGate
)
from .orthogonal_features import OrthogonalFeatureProcessor
from .negative_controls import (
    generate_random_correction,
    generate_shuffled_correction,
    generate_permuted_pairwise,
    generate_random_monotonic_control
)
from .statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_error_concentration,
    compute_protein_dna_subgroups
)

__all__ = [
    "LinearGainCalibrator",
    "MonotonicSplineCalibrator",
    "IsotonicCalibrator",
    "PiecewiseLinearCalibrator",
    "LowCapacityGAMCalibrator",
    "Bilinear2DCalibrator",
    "Stage23SafetyGate",
    "OrthogonalFeatureProcessor",
    "generate_random_correction",
    "generate_shuffled_correction",
    "generate_permuted_pairwise",
    "generate_random_monotonic_control",
    "run_paired_bootstrap",
    "run_permutation_test",
    "run_complex_level_analysis",
    "compute_error_concentration",
    "compute_protein_dna_subgroups"
]
