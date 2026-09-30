"""
Stage 30: Delta-Patch Representation & Interaction Edit Graph
=============================================================
Explicitly models the mutation as an interaction-edit graph:
    P_WT -> Graph Edit -> P_MUT
    ΔP = Canonical(P_MUT) - Canonical(P_WT)

Crucial Rule:
    Never collapse WT and MUT states into a single undirected embedding.
    Preserves directional edit signatures.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from .transformation import MutationTransformation, build_mutation_transformation


@dataclass
class DeltaPatchRecord:
    mutation_key: str
    pdb_id: str
    wt_entity: str
    mut_entity: str
    is_dna: bool
    wt_token: np.ndarray       # (60,) static WT patch signature (from Stage 29)
    mut_token: np.ndarray      # (60,) static MUT patch signature
    delta_token: np.ndarray    # (60,) directional delta: MUT - WT
    transformation: MutationTransformation  # (52,) multi-level transformation
    stage26_pred: float = 0.0
    stage26_residual: float = 0.0
    observed_ddg: float = 0.0


def construct_delta_patch(
    row: Dict,
    wt_token: Optional[np.ndarray] = None,
    mut_token: Optional[np.ndarray] = None,
    s26_pred: float = 0.0,
    ddg_obs: float = 0.0,
) -> DeltaPatchRecord:
    """
    Constructs an explicit directional delta patch record.
    """
    trans = build_mutation_transformation(row)

    if wt_token is None:
        wt_token = np.zeros(60, dtype=np.float32)
    if mut_token is None:
        # Construct MUT token by adding transformation deltas to WT token
        mut_token = wt_token.copy()
        # Direct addition in chemical, coordinate, and contact segments
        mut_token[48:60] += trans.t_chem[:12].astype(np.float32)

    delta_tok = mut_token - wt_token
    res = float(ddg_obs - s26_pred)

    return DeltaPatchRecord(
        mutation_key=str(row.get('canonical_mutation_key', f"{row.get('pdb_id')}_{row.get('pos')}")),
        pdb_id=str(row.get('pdb_id', '')),
        wt_entity=str(row.get('wt_entity', 'ALA')),
        mut_entity=str(row.get('mut_entity', 'ALA')),
        is_dna=trans.is_dna,
        wt_token=wt_token,
        mut_token=mut_token,
        delta_token=delta_tok,
        transformation=trans,
        stage26_pred=float(s26_pred),
        stage26_residual=res,
        observed_ddg=float(ddg_obs),
    )
