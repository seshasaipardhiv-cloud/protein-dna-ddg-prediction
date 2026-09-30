"""
Composite Thermodynamic Engine: Context-Conditioned Landscape (C-TML)
======================================================================
Implements:
    DeltaDelta G_C-TML = gamma(z_complex) * DeltaPhi_bound + DeltaDelta G_unbound(WT -> MUT)

Guarantees:
1. Strict reverse mutation antisymmetry: DeltaDelta G(MUT -> WT) = - DeltaDelta G(WT -> MUT)
2. Strict positive context scaling: gamma(z_complex) > 0
3. Additive decomposition into bound interface state and unbound monomer desolvation
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from .context_encoder import ComplexContext, ContextScalingNetwork
from .unbound_state import UnboundDesolvationEngine
from .bound_potential import BoundStatePotential
from .potential_difference import compute_bound_potential_difference


class CompositeThermodynamicEngine:
    """
    Unified C-TML prediction engine combining context scaling, bound potential,
    and unbound desolvation.
    """
    def __init__(
        self,
        context_network: Optional[ContextScalingNetwork] = None,
        bound_potential: Optional[BoundStatePotential] = None,
        unbound_engine: Optional[UnboundDesolvationEngine] = None,
    ):
        self.context_net = context_network or ContextScalingNetwork()
        self.bound_pot = bound_potential or BoundStatePotential()
        self.unbound_eng = unbound_engine or UnboundDesolvationEngine()

    def predict_single(
        self,
        wt_vector: np.ndarray,
        mut_vector: np.ndarray,
        context: ComplexContext,
        wt_entity: str,
        mut_entity: str,
        is_dna: bool = False,
    ) -> Dict[str, float]:
        """
        Predicts thermodynamic components for a single mutation.
        """
        # 1. Context scaling factor gamma > 0
        gamma = self.context_net.forward(context.full_vector)

        # 2. Bound potential difference DeltaPhi_bound
        phi_wt = self.bound_pot.compute_potential(wt_vector)
        phi_mut = self.bound_pot.compute_potential(mut_vector)
        delta_phi = compute_bound_potential_difference(phi_wt, phi_mut)

        # 3. Unbound monomer desolvation DeltaDelta G_unbound
        ddg_unbound = self.unbound_eng.compute_single(wt_entity, mut_entity, is_dna=is_dna)

        # 4. Composite raw prediction
        ddg_composite = float(gamma * delta_phi + ddg_unbound)

        return {
            'phi_wt': float(phi_wt),
            'phi_mut': float(phi_mut),
            'delta_phi_bound': float(delta_phi),
            'gamma': float(gamma),
            'scaled_bound_ddg': float(gamma * delta_phi),
            'ddg_unbound': float(ddg_unbound),
            'ddg_composite': float(ddg_composite),
        }

    def predict_batch(
        self,
        wt_vectors: np.ndarray,
        mut_vectors: np.ndarray,
        context_vectors: np.ndarray,
        wt_entities: List[str],
        mut_entities: List[str],
        is_dna_list: List[bool],
    ) -> Dict[str, np.ndarray]:
        """
        Vectorized batch prediction.
        """
        # Context scaling
        gamma = self.context_net.forward(context_vectors)

        # Bound potentials
        _, _, delta_phi = self.bound_pot.compute_complex_potentials(wt_vectors, mut_vectors)

        # Unbound desolvation
        ddg_unbound = np.array([
            self.unbound_eng.compute_single(wt, mut, is_dna=is_d)
            for wt, mut, is_d in zip(wt_entities, mut_entities, is_dna_list)
        ], dtype=np.float32)

        # Composite prediction
        scaled_bound = gamma * delta_phi
        ddg_composite = scaled_bound + ddg_unbound

        return {
            'delta_phi_bound': delta_phi,
            'gamma': gamma,
            'scaled_bound_ddg': scaled_bound,
            'ddg_unbound': ddg_unbound,
            'ddg_composite': ddg_composite,
        }


def compute_composite_ddg(
    gamma: float,
    delta_phi_bound: float,
    ddg_unbound: float,
) -> float:
    return float(gamma * delta_phi_bound + ddg_unbound)
