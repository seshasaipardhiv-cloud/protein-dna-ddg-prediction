"""
Stage 31: Complex-Level Thermodynamic Mutation Graph
====================================================
Constructs within-complex mutation graphs:
    Nodes: Molecular states (WT state + mutant states M_1, M_2, ...)
    Edges: Observed mutations WT -> M_k storing observed ΔΔG, uncertainty, type.

The learned scalar state potential must explain edge values through node potentials:
    Edge(WT -> M_k) = Φ(WT) - Φ(M_k) ≈ ΔΔG_k
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .state_encoder import MolecularState


@dataclass
class MutationEdge:
    edge_id: str
    mutation_key: str
    source_node: str     # WT state id
    target_node: str     # Mutant state id
    observed_ddg: float
    uncertainty: float
    is_dna: bool
    mutation_type: str


@dataclass
class ComplexMutationGraph:
    pdb_id: str
    wt_state: MolecularState
    mutant_states: Dict[str, MolecularState]   # key -> MolecularState
    edges: List[MutationEdge]

    @property
    def num_mutants(self) -> int:
        return len(self.mutant_states)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def get_all_state_vectors(self) -> Tuple[List[str], np.ndarray]:
        """Returns list of state IDs and stacked (K+1, 112) feature matrix."""
        state_ids = [self.wt_state.state_id]
        vectors = [self.wt_state.full_vector]
        for key, mut_state in self.mutant_states.items():
            state_ids.append(mut_state.state_id)
            vectors.append(mut_state.full_vector)
        return state_ids, np.stack(vectors, axis=0)


def build_complex_mutation_graph(
    pdb_id: str,
    wt_state: MolecularState,
    mutations: List[Dict],
) -> ComplexMutationGraph:
    """
    Constructs a ComplexMutationGraph for a single PDB complex.
    """
    mut_states = {}
    edges = []

    for m in mutations:
        m_key = str(m['mutation_key'])
        m_state = m['mutant_state']
        mut_states[m_key] = m_state

        edge = MutationEdge(
            edge_id=f"{pdb_id}_{m_key}",
            mutation_key=m_key,
            source_node=wt_state.state_id,
            target_node=m_state.state_id,
            observed_ddg=float(m.get('observed_ddg', 0.0)),
            uncertainty=float(m.get('uncertainty', 0.5)),
            is_dna=bool(m.get('is_dna', False)),
            mutation_type=str(m.get('mutation_type', 'protein_single_point')),
        )
        edges.append(edge)

    return ComplexMutationGraph(
        pdb_id=str(pdb_id),
        wt_state=wt_state,
        mutant_states=mut_states,
        edges=edges,
    )
