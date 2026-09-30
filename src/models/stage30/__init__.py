"""
Stage 30: Counterfactual Mutation-Transformation Atlas & Residual Correction
=============================================================================
Public API
"""

from .transformation import (
    MutationTransformation,
    build_mutation_transformation,
    compute_chemical_transformation,
    compute_geometric_transformation,
    compute_contact_transformation,
    compute_shape_transformation,
    reverse_transformation,
)
from .delta_patch import (
    DeltaPatchRecord,
    construct_delta_patch,
)
from .transformation_similarity import (
    compute_transformation_distances,
)
from .residual_atlas import (
    ResidualAtlasEntry,
    MutationTransformationAtlas,
)
from .transport import (
    compute_transport_quality,
)
from .retrieval import (
    TransformationRetrievalResult,
    retrieve_transformation_analogues,
    weighted_median,
)
from .kernel_model import (
    TransformationKernelModel,
)
from .metric_learning import (
    TransformationMetricModel,
)
from .uncertainty import (
    TransformationUncertaintyCalibrator,
)
from .shrinkage import (
    AdaptiveShrinkage,
)
from .fusion import (
    fuse_stage26_with_residual,
)
from .inference import (
    SST_BENCHMARK,
    S26_CHAMPION_R2,
    S26_CHAMPION_SSE,
    S26_CHAMPION_R,
    S26_CHAMPION_MAE,
    S26_CHAMPION_RMSE,
    STAGE26_BASELINE,
    compute_metrics,
    evaluate_stage30_safety_gate,
)

__all__ = [
    'MutationTransformation',
    'build_mutation_transformation',
    'compute_chemical_transformation',
    'compute_geometric_transformation',
    'compute_contact_transformation',
    'compute_shape_transformation',
    'reverse_transformation',
    'DeltaPatchRecord',
    'construct_delta_patch',
    'compute_transformation_distances',
    'ResidualAtlasEntry',
    'MutationTransformationAtlas',
    'compute_transport_quality',
    'TransformationRetrievalResult',
    'retrieve_transformation_analogues',
    'weighted_median',
    'TransformationKernelModel',
    'TransformationMetricModel',
    'TransformationUncertaintyCalibrator',
    'AdaptiveShrinkage',
    'fuse_stage26_with_residual',
    'SST_BENCHMARK',
    'S26_CHAMPION_R2',
    'S26_CHAMPION_SSE',
    'S26_CHAMPION_R',
    'S26_CHAMPION_MAE',
    'S26_CHAMPION_RMSE',
    'compute_metrics',
    'evaluate_stage30_safety_gate',
]
