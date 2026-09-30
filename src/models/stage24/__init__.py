"""
Stage 24 Package Exports
"""

from .pairwise_architectures import (
    ProteinPairwiseEncoder,
    DNAPairwiseEncoder,
    SharedPairwiseEncoder,
    compute_pairwise_ranking_loss
)

from .rank_normalizer import PairwiseRankNormalizer

from .hierarchical_pooling import (
    fit_global_alpha_ols,
    fit_global_alpha_huber,
    fit_global_alpha_weighted,
    HierarchicalPartialPooler,
    Stage24SafetyGate
)

from .negative_controls import (
    generate_shuffled_signal,
    generate_random_matched_correction,
    generate_swapped_partner_correction,
    generate_random_partner_alphas
)

from .statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration
)

__all__ = [
    "ProteinPairwiseEncoder",
    "DNAPairwiseEncoder",
    "SharedPairwiseEncoder",
    "compute_pairwise_ranking_loss",
    "PairwiseRankNormalizer",
    "fit_global_alpha_ols",
    "fit_global_alpha_huber",
    "fit_global_alpha_weighted",
    "HierarchicalPartialPooler",
    "Stage24SafetyGate",
    "generate_shuffled_signal",
    "generate_random_matched_correction",
    "generate_swapped_partner_correction",
    "generate_random_partner_alphas",
    "run_paired_bootstrap",
    "run_permutation_test",
    "run_complex_level_analysis",
    "compute_protein_dna_subgroups",
    "compute_error_concentration"
]
