"""
Stage 26 - Local Interaction Graph & Graph Difference Operator
==============================================================
Constructs:
  - Local WT and MUT multi-relational interaction graphs G_WT and G_MUT
  - Graph Difference Operator: Delta G = G_MUT - G_WT
  - Interaction event classifications:
      CREATED, DESTROYED, STRENGTHENED, WEAKENED, GEOMETRICALLY_SHIFTED, CHEMICALLY_CHANGED
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional


# Interaction types (indices 0 to 6)
RELATION_NAMES = [
    "covalent_backbone",
    "intra_protein_contact",
    "protein_dna_contact",
    "hydrogen_bond",
    "salt_bridge_electrostatic",
    "stacking_aromatic",
    "spatial_proximity_neighborhood"
]


class LocalInteractionGraphBuilder:
    """
    Constructs compact local interaction graph representations for WT and MUT states.
    Nodes: 16-dim physicochemical descriptors (charge, hydro, volume, polarity, donors, acceptors, etc.)
    Edges: 7-dim relational interaction vectors (counts / strengths across 7 interaction types).
    """
    def __init__(self, radius_angstrom: float = 6.0):
        self.radius = radius_angstrom

    def build_graph_representations(
        self,
        df: pd.DataFrame,
        wt_nodes: np.ndarray,
        mut_nodes: np.ndarray,
        rel_edges_wt: np.ndarray,
        rel_edges_mut: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Validates and packages local interaction graph structures.
        """
        assert len(wt_nodes) == len(mut_nodes) == len(rel_edges_wt) == len(rel_edges_mut) == len(df)
        return {
            "wt_nodes": wt_nodes.astype(np.float32),
            "mut_nodes": mut_nodes.astype(np.float32),
            "rel_edges_wt": rel_edges_wt.astype(np.float32),
            "rel_edges_mut": rel_edges_mut.astype(np.float32)
        }


class GraphDifferenceOperator:
    """
    Computes delta interaction field:
      Delta e = e_MUT - e_WT
    Classifies edge changes:
      - CREATED: wt == 0 and mut > 0
      - DESTROYED: wt > 0 and mut == 0
      - STRENGTHENED: mut > wt > 0
      - WEAKENED: wt > mut > 0
      - GEOMETRICALLY_SHIFTED: spatial proximity shifts
      - CHEMICALLY_CHANGED: node property delta != 0
    """
    def __init__(self):
        pass

    def compute_graph_differences(
        self,
        wt_nodes: np.ndarray,
        mut_nodes: np.ndarray,
        rel_edges_wt: np.ndarray,
        rel_edges_mut: np.ndarray
    ) -> Dict[str, np.ndarray]:
        N = len(wt_nodes)
        delta_nodes = mut_nodes - wt_nodes
        delta_edges = rel_edges_mut - rel_edges_wt

        # Classify edge events across the 7 relations
        created = np.where((rel_edges_wt < 0.1) & (rel_edges_mut >= 0.5), rel_edges_mut, 0.0)
        destroyed = np.where((rel_edges_wt >= 0.5) & (rel_edges_mut < 0.1), rel_edges_wt, 0.0)
        strengthened = np.where((rel_edges_wt >= 0.5) & (rel_edges_mut > rel_edges_wt), rel_edges_mut - rel_edges_wt, 0.0)
        weakened = np.where((rel_edges_mut >= 0.5) & (rel_edges_wt > rel_edges_mut), rel_edges_wt - rel_edges_mut, 0.0)

        # Geometric shift: change in spatial neighborhood edge (relation index 6)
        geom_shift = np.abs(delta_edges[:, 6:7])

        # Chemical change: L2 norm of node property change
        chem_change = np.linalg.norm(delta_nodes, axis=1, keepdims=True)

        return {
            "delta_nodes": delta_nodes.astype(np.float32),
            "delta_edges": delta_edges.astype(np.float32),
            "created_edges": created.astype(np.float32),
            "destroyed_edges": destroyed.astype(np.float32),
            "strengthened_edges": strengthened.astype(np.float32),
            "weakened_edges": weakened.astype(np.float32),
            "geom_shift": geom_shift.astype(np.float32),
            "chem_change": chem_change.astype(np.float32)
        }


def assemble_interaction_event_features(graph_diffs: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Concatenates:
      - created edges (7 dim)
      - destroyed edges (7 dim)
      - strengthened edges (7 dim)
      - weakened edges (7 dim)
      - delta edges (7 dim)
      - geom shift (1 dim)
      - chem change (1 dim)
    Total = 37 dimensions of structured interaction changes.
    """
    event_feats = np.hstack([
        graph_diffs['created_edges'],
        graph_diffs['destroyed_edges'],
        graph_diffs['strengthened_edges'],
        graph_diffs['weakened_edges'],
        graph_diffs['delta_edges'],
        graph_diffs['geom_shift'],
        graph_diffs['chem_change']
    ])
    return event_feats.astype(np.float32)
