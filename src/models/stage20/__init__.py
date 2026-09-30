"""
Stage 20 Model Package
======================
Conditional Mutation Landscape + Pairwise-to-Absolute Calibration + Hierarchical Observation Model
"""

from .mutation_state import (
    StructuredMutationStateBuilder,
    get_entity_properties,
    compute_physicochemical_deltas,
    compute_structural_novelty,
    canonicalize_entity
)
from .mutation_landscape import (
    MutationLandscapeGraph,
    compute_mutation_distance_matrix
)
from .relative_encoder import (
    SiameseMutationEncoder,
    compute_pairwise_loss,
    compute_triplet_loss
)
from .absolute_calibrator import (
    GlobalIsotonicCalibrator,
    MonotonicSplineCalibrator,
    ContextualCalibrator
)
from .hierarchical_observation import HierarchicalObservationModel
from .heteroscedastic_uncertainty import (
    HeteroscedasticUncertaintyModel,
    gaussian_nll_loss,
    evaluate_uncertainty_calibration
)
from .champion_error_field import (
    ChampionErrorField,
    TwoHeadStage20Model,
    ChampionSafetyGate
)
