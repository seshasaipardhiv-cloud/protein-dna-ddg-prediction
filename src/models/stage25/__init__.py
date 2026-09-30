"""
Stage 25 - Package Initialization
"""

from src.models.stage25.invariant_encoder import (
    GradientReversalFunction,
    GradientReversalLayer,
    ComplexInvariantMutationEncoder,
    compute_pairwise_order_loss
)
from src.models.stage25.contrastive_loss import (
    build_cross_complex_pairs,
    CrossComplexContrastiveLoss,
    DistributionallyRobustLoss
)
from src.models.stage25.invariance_probes import (
    ComplexIDProbe,
    ResidualProbe,
    compute_orthogonality_metrics,
    compute_mutation_preservation,
    compute_complex_swap_sensitivity
)
from src.models.stage25.negative_controls import (
    generate_shuffled_complex_labels,
    generate_shuffled_residuals,
    generate_random_embedding,
    generate_complex_id_only_embedding,
    generate_random_cross_complex_pairs
)
from src.models.stage25.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration
)
from src.models.stage25.safety_gate import Stage25SafetyGate

__all__ = [
    "GradientReversalFunction",
    "GradientReversalLayer",
    "ComplexInvariantMutationEncoder",
    "compute_pairwise_order_loss",
    "build_cross_complex_pairs",
    "CrossComplexContrastiveLoss",
    "DistributionallyRobustLoss",
    "ComplexIDProbe",
    "ResidualProbe",
    "compute_orthogonality_metrics",
    "compute_mutation_preservation",
    "compute_complex_swap_sensitivity",
    "generate_shuffled_complex_labels",
    "generate_shuffled_residuals",
    "generate_random_embedding",
    "generate_complex_id_only_embedding",
    "generate_random_cross_complex_pairs",
    "run_paired_bootstrap",
    "run_permutation_test",
    "run_complex_level_analysis",
    "compute_protein_dna_subgroups",
    "compute_error_concentration",
    "Stage25SafetyGate"
]
