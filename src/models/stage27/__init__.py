"""
Stage 27 - Unlabeled Complex-Set Adaptation & Mixture-of-Experts Residual Transport
"""

from src.models.stage27.complex_set_encoder import (
    PermutationInvariantSetEncoder,
    encode_all_complex_sets
)
from src.models.stage27.regime_discovery import (
    LatentRegimeManager,
    compute_sinkhorn_ot_distance
)
from src.models.stage27.moe_residual_transport import (
    ResidualExpert,
    MixtureOfExpertsResidualModel,
    compute_expert_diversity_loss,
    compute_orthogonal_residual_loss
)
from src.models.stage27.target_free_adapter import TargetFreeComplexAdapter
from src.models.stage27.negative_controls import (
    generate_shuffled_complex_context,
    generate_shuffled_regime_labels,
    generate_random_prototypes,
    generate_random_complex_sets,
    verify_target_independence
)
from src.models.stage27.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_error_concentration
)
from src.models.stage27.safety_gate import Stage27SafetyGate

__all__ = [
    "PermutationInvariantSetEncoder",
    "encode_all_complex_sets",
    "LatentRegimeManager",
    "compute_sinkhorn_ot_distance",
    "ResidualExpert",
    "MixtureOfExpertsResidualModel",
    "compute_expert_diversity_loss",
    "compute_orthogonal_residual_loss",
    "TargetFreeComplexAdapter",
    "generate_shuffled_complex_context",
    "generate_shuffled_regime_labels",
    "generate_random_prototypes",
    "generate_random_complex_sets",
    "verify_target_independence",
    "run_paired_bootstrap",
    "run_permutation_test",
    "run_complex_level_analysis",
    "compute_error_concentration",
    "Stage27SafetyGate"
]
