"""
Stage 35: mmCSM Residual Microscope & Interaction-Network Signal
================================================================
Public API exports.
"""

from src.models.stage35.residual_target import construct_stage26_oof_residuals
from src.models.stage35.feature_blocks import (
    get_feature_block,
    GRAPH_COLS,
    DYNAMICS_COLS,
    NETWORK_COLS,
    PHYSICOCHEMICAL_COLS,
    NUCLEIC_COLS,
)
from src.models.stage35.mmcsm_residual import MMCSMResidualModel
from src.models.stage35.alpha_selection import (
    evaluate_alpha_grid,
    select_optimal_oof_alpha,
    compute_alpha_fold_stability,
    CANDIDATE_ALPHAS,
)
from src.models.stage35.confidence_gate import SupportConfidenceGate
from src.models.stage35.shrinkage import apply_alpha_shrinkage, clip_residual_correction
from src.models.stage35.statistics import (
    compute_paired_bootstrap,
    compute_paired_permutation_test,
    compute_complex_level_analysis,
    compute_error_concentration,
)
from src.models.stage35.inference import (
    compute_metrics,
    evaluate_stage35_promotion_rule,
    STAGE26_BASELINE,
)

__all__ = [
    'construct_stage26_oof_residuals',
    'get_feature_block',
    'GRAPH_COLS',
    'DYNAMICS_COLS',
    'NETWORK_COLS',
    'PHYSICOCHEMICAL_COLS',
    'NUCLEIC_COLS',
    'MMCSMResidualModel',
    'evaluate_alpha_grid',
    'select_optimal_oof_alpha',
    'compute_alpha_fold_stability',
    'CANDIDATE_ALPHAS',
    'SupportConfidenceGate',
    'apply_alpha_shrinkage',
    'clip_residual_correction',
    'compute_paired_bootstrap',
    'compute_paired_permutation_test',
    'compute_complex_level_analysis',
    'compute_error_concentration',
    'compute_metrics',
    'evaluate_stage35_promotion_rule',
    'STAGE26_BASELINE',
]
