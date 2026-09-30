"""
Stage 33: Uncertainty-Gated Thermodynamic Landscape (G-TML)
===========================================================
Core Architecture Package:
- state_encoder.py: 112-dimensional shared state encoder
- state_potential.py: Latent scalar thermodynamic potential Phi(state)
- potential_difference.py: DeltaPhi = Phi(WT) - Phi(MUT) with gauge invariance and sign antisymmetry
- novelty_gate.py: Smooth novelty attenuation gate G_novelty(d_nov) in [0, 1]
- uncertainty_gate.py: Aleatoric uncertainty confidence gate G_uncertainty(sigma^2) in [0, 1]
- interface_invariant.py: Physically bounded interface area fraction f_interface in [0, 1]
- bounded_coupling.py: Dual-gated bounded residual injection engine with hard physical clipping
- calibration.py: Out-of-fold calibration and hyperparameter tuning
- fusion.py: Fusion with Stage 26 global baseline
- inference.py: Strict anti-rounding promotion safety gate and evaluation metrics
"""

from .state_encoder import (
    MolecularState,
    build_molecular_state,
    SharedStateEncoder,
)
from .state_potential import (
    StatePotentialHead,
    StatePotentialModel,
)
from .potential_difference import (
    compute_potential_difference,
    verify_gauge_invariance,
    verify_reverse_mutation_symmetry,
)
from .novelty_gate import (
    NoveltyAttenuationGate,
    compute_novelty_gate,
    compute_novelty_gate_batch,
)
from .uncertainty_gate import (
    UncertaintyConfidenceGate,
    compute_uncertainty_gate,
    compute_uncertainty_gate_batch,
)
from .interface_invariant import (
    InterfaceAreaFraction,
    extract_interface_fraction,
)
from .bounded_coupling import (
    DualGatedCouplingEngine,
    compute_gated_residual,
    compute_gated_residual_batch,
)
from .calibration import (
    GatedLandscapeCalibrator,
)
from .fusion import (
    fuse_stage26_with_gated_landscape,
)
from .inference import (
    compute_metrics,
    evaluate_stage33_safety_gate,
    STAGE26_BASELINE,
)

__all__ = [
    "MolecularState",
    "build_molecular_state",
    "SharedStateEncoder",
    "StatePotentialHead",
    "StatePotentialModel",
    "compute_potential_difference",
    "verify_gauge_invariance",
    "verify_reverse_mutation_symmetry",
    "NoveltyAttenuationGate",
    "compute_novelty_gate",
    "compute_novelty_gate_batch",
    "UncertaintyConfidenceGate",
    "compute_uncertainty_gate",
    "compute_uncertainty_gate_batch",
    "InterfaceAreaFraction",
    "extract_interface_fraction",
    "DualGatedCouplingEngine",
    "compute_gated_residual",
    "compute_gated_residual_batch",
    "GatedLandscapeCalibrator",
    "fuse_stage26_with_gated_landscape",
    "compute_metrics",
    "evaluate_stage33_safety_gate",
    "STAGE26_BASELINE",
]
