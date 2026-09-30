"""
Stage 36: Two-Channel Physics-Conditioned Residual Fusion
=========================================================
Exports core models, features, diagnostics, and inference functions.
"""

from .channel_a import (
    CHANNEL_A_GRAPH_SHELLS,
    CHANNEL_A_PHYSICOCHEMICAL,
    CHANNEL_A_ALL_COLS,
    extract_channel_a_features,
    ChannelAModel,
)

from .channel_b_hbond import (
    CHANNEL_B_HBOND_COLS,
    extract_channel_b_features,
    ChannelBHBondModel,
)

from .orthogonality import (
    compute_orthogonality_metrics,
    compute_incremental_residual_test,
    compute_cross_channel_redundancy_test,
)

from .nested_calibration import (
    fit_bounded_two_channel_coefficients,
    run_nested_oof_calibration,
)

from .interaction_terms import (
    build_graph_chemistry_interactions,
    build_chemistry_hbond_interactions,
)

from .shrinkage import (
    apply_two_channel_shrinkage,
    compute_empirical_bayes_shrinkage,
)

from .clipping import (
    clip_channel_prediction,
    compute_adaptive_clip_bound,
)

from .confidence import (
    apply_hbond_presence_gate,
    apply_contact_density_gate,
    apply_confidence_gate_suite,
)

from .inference import (
    STAGE35_CHAMPION,
    STAGE26_BASELINE,
    compute_metrics,
    fuse_stage36_predictions,
    evaluate_stage36_promotion_rule,
)

__all__ = [
    'CHANNEL_A_GRAPH_SHELLS',
    'CHANNEL_A_PHYSICOCHEMICAL',
    'CHANNEL_A_ALL_COLS',
    'extract_channel_a_features',
    'ChannelAModel',
    'CHANNEL_B_HBOND_COLS',
    'extract_channel_b_features',
    'ChannelBHBondModel',
    'compute_orthogonality_metrics',
    'compute_incremental_residual_test',
    'compute_cross_channel_redundancy_test',
    'fit_bounded_two_channel_coefficients',
    'run_nested_oof_calibration',
    'build_graph_chemistry_interactions',
    'build_chemistry_hbond_interactions',
    'apply_two_channel_shrinkage',
    'compute_empirical_bayes_shrinkage',
    'clip_channel_prediction',
    'compute_adaptive_clip_bound',
    'apply_hbond_presence_gate',
    'apply_contact_density_gate',
    'apply_confidence_gate_suite',
    'STAGE35_CHAMPION',
    'STAGE26_BASELINE',
    'compute_metrics',
    'fuse_stage36_predictions',
    'evaluate_stage36_promotion_rule',
]
