"""
Stage 32: Context-Conditioned Thermodynamic Mutation Landscape (C-TML)
======================================================================
Core Architecture Package:
- context_encoder.py: Global complex context encoder & strictly positive scaling factor gamma(z_complex) > 0
- unbound_state.py: Explicit monomer desolvation free energy DeltaDelta G_unbound(WT -> MUT)
- bound_potential.py: Bound state scalar potential Phi_bound(s)
- potential_difference.py: Delta Phi_bound with exact gauge invariance and sign antisymmetry
- scaled_potential.py: Composite thermodynamic engine: DeltaDelta G = gamma * DeltaPhi + DeltaDelta G_unbound
- pairwise_energy.py: Within-complex pairwise relative-energy consistency
- uncertainty.py: Heteroscedastic Student-t vs Gaussian likelihood
- calibration.py: Energy difference calibration and shrinkage optimization
- novelty.py: Complex context novelty and state novelty detection
- fusion.py: Fusion with Stage 26 informative prior
- inference.py: Strict anti-rounding promotion safety gate and evaluation metrics
"""

from .context_encoder import (
    ComplexContext,
    extract_complex_context,
    ContextScalingNetwork,
    compute_context_scaling_batch,
)
from .unbound_state import (
    UnboundDesolvationEngine,
    compute_unbound_desolvation,
    compute_unbound_desolvation_batch,
)
from .bound_potential import (
    BoundStatePotential,
    BoundPotentialHead,
)
from .potential_difference import (
    compute_bound_potential_difference,
    verify_bound_gauge_invariance,
    verify_bound_reverse_symmetry,
)
from .scaled_potential import (
    CompositeThermodynamicEngine,
    compute_composite_ddg,
)
from .pairwise_energy import (
    compute_within_complex_pairs,
    compute_pairwise_relative_loss,
)
from .uncertainty import (
    HeteroscedasticUncertaintyModel,
    compute_uncertainty_calibration,
)
from .calibration import (
    ContextLandscapeCalibrator,
)
from .novelty import (
    ContextNoveltyDetector,
)
from .fusion import (
    fuse_stage26_with_context_landscape,
)
from .inference import (
    compute_metrics,
    evaluate_stage32_safety_gate,
    STAGE26_BASELINE,
)

__all__ = [
    "ComplexContext",
    "extract_complex_context",
    "ContextScalingNetwork",
    "compute_context_scaling_batch",
    "UnboundDesolvationEngine",
    "compute_unbound_desolvation",
    "compute_unbound_desolvation_batch",
    "BoundStatePotential",
    "BoundPotentialHead",
    "compute_bound_potential_difference",
    "verify_bound_gauge_invariance",
    "verify_bound_reverse_symmetry",
    "CompositeThermodynamicEngine",
    "compute_composite_ddg",
    "compute_within_complex_pairs",
    "compute_pairwise_relative_loss",
    "HeteroscedasticUncertaintyModel",
    "compute_uncertainty_calibration",
    "ContextLandscapeCalibrator",
    "ContextNoveltyDetector",
    "fuse_stage26_with_context_landscape",
    "compute_metrics",
    "evaluate_stage32_safety_gate",
    "STAGE26_BASELINE",
]
