"""
Stage 31: Thermodynamic Mutation Landscape & State-Potential Architecture
========================================================================
Public API:
- MolecularState, build_molecular_state, SharedStateEncoder
- StatePotentialHead
- compute_potential_difference, verify_gauge_invariance, verify_reverse_mutation_symmetry
- compute_within_complex_pairs, compute_pairwise_relative_loss
- ComplexMutationGraph, MutationEdge, build_complex_mutation_graph
- compute_cycle_closure_error, evaluate_virtual_cycles, compute_path_inconsistency
- HeteroscedasticUncertaintyModel, compute_uncertainty_calibration
- EnergyDifferenceCalibrator
- StateNoveltyDetector
- fuse_stage26_with_state_potential
- compute_metrics, evaluate_stage31_safety_gate, STAGE26_BASELINE
"""

from .state_encoder import (
    MolecularState,
    build_molecular_state,
    SharedStateEncoder,
    normalize_entity,
)
from .state_potential import (
    StatePotentialHead,
)
from .potential_difference import (
    compute_potential_difference,
    compute_potential_difference_batch,
    verify_gauge_invariance,
    verify_reverse_mutation_symmetry,
)
from .pairwise_energy import (
    compute_within_complex_pairs,
    compute_pairwise_relative_loss,
)
from .mutation_graph import (
    ComplexMutationGraph,
    MutationEdge,
    build_complex_mutation_graph,
)
from .cycle_consistency import (
    compute_cycle_closure_error,
    evaluate_virtual_cycles,
    compute_path_inconsistency,
)
from .uncertainty import (
    HeteroscedasticUncertaintyModel,
    compute_uncertainty_calibration,
)
from .calibration import (
    EnergyDifferenceCalibrator,
)
from .novelty import (
    StateNoveltyDetector,
)
from .fusion import (
    fuse_stage26_with_state_potential,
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
    evaluate_stage31_safety_gate,
)

__all__ = [
    'MolecularState',
    'build_molecular_state',
    'SharedStateEncoder',
    'normalize_entity',
    'StatePotentialHead',
    'compute_potential_difference',
    'compute_potential_difference_batch',
    'verify_gauge_invariance',
    'verify_reverse_mutation_symmetry',
    'compute_within_complex_pairs',
    'compute_pairwise_relative_loss',
    'ComplexMutationGraph',
    'MutationEdge',
    'build_complex_mutation_graph',
    'compute_cycle_closure_error',
    'evaluate_virtual_cycles',
    'compute_path_inconsistency',
    'HeteroscedasticUncertaintyModel',
    'compute_uncertainty_calibration',
    'EnergyDifferenceCalibrator',
    'StateNoveltyDetector',
    'fuse_stage26_with_state_potential',
    'SST_BENCHMARK',
    'S26_CHAMPION_R2',
    'S26_CHAMPION_SSE',
    'S26_CHAMPION_R',
    'S26_CHAMPION_MAE',
    'S26_CHAMPION_RMSE',
    'STAGE26_BASELINE',
    'compute_metrics',
    'evaluate_stage31_safety_gate',
]
