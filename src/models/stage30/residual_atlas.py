"""
Stage 30: Mutation-Transformation & Residual Atlas
==================================================
Constructs and maintains the training-only transformation atlas
paired with Stage 26 Out-Of-Fold residuals:
    r_i = y_true_i - y_stage26_oof_i

Strict Rules:
    1. Zero benchmark PDB complexes in any atlas.
    2. Stage 26 predictions must be strictly out-of-fold (OOF) to prevent residual leakage.
    3. Cross-fold atlas isolation in GroupKFold cross-validation.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .delta_patch import DeltaPatchRecord


@dataclass
class ResidualAtlasEntry:
    entry_id: int
    mutation_key: str
    pdb_id: str
    chain_id: str
    pos: int
    wt_entity: str
    mut_entity: str
    is_dna: bool
    observed_ddg: float
    stage26_oof_pred: float
    stage26_residual: float  # r_i = y_obs - y_s26_oof
    patch_record: DeltaPatchRecord
    fold: int
    protein_family: str = "UNKNOWN"
    dna_motif: str = "UNKNOWN"


class MutationTransformationAtlas:
    """
    Directional transformation atlas holding training mutations and their Stage 26 OOF residuals.
    """
    def __init__(self, fold_id: int = -1, name: str = "TransformationAtlas"):
        self.fold_id = fold_id
        self.name = name
        self.entries: List[ResidualAtlasEntry] = []
        self.pdb_set: Set[str] = set()
        self.mutation_keys: Set[str] = set()

    def add_entry(
        self,
        mutation_key: str,
        pdb_id: str,
        chain_id: str,
        pos: int,
        wt_entity: str,
        mut_entity: str,
        is_dna: bool,
        observed_ddg: float,
        stage26_oof_pred: float,
        patch_record: DeltaPatchRecord,
        fold: int,
        protein_family: str = "UNKNOWN",
        dna_motif: str = "UNKNOWN",
    ):
        idx = len(self.entries)
        residual = float(observed_ddg - stage26_oof_pred)

        entry = ResidualAtlasEntry(
            entry_id=idx,
            mutation_key=mutation_key,
            pdb_id=str(pdb_id),
            chain_id=str(chain_id),
            pos=int(pos),
            wt_entity=str(wt_entity),
            mut_entity=str(mut_entity),
            is_dna=bool(is_dna),
            observed_ddg=float(observed_ddg),
            stage26_oof_pred=float(stage26_oof_pred),
            stage26_residual=residual,
            patch_record=patch_record,
            fold=int(fold),
            protein_family=protein_family,
            dna_motif=dna_motif,
        )
        self.entries.append(entry)
        self.pdb_set.add(str(pdb_id).upper())
        self.mutation_keys.add(mutation_key)

    def __len__(self) -> int:
        return len(self.entries)

    def get_transformations(self):
        return [e.patch_record.transformation for e in self.entries]

    def get_residuals(self) -> np.ndarray:
        return np.array([e.stage26_residual for e in self.entries], dtype=np.float64)

    def verify_isolation(self, forbidden_pdbs: Set[str]) -> bool:
        forbidden_upper = {p.upper() for p in forbidden_pdbs}
        overlap = self.pdb_set & forbidden_upper
        if len(overlap) > 0:
            raise ValueError(f"LEAKAGE DETECTED: {len(overlap)} forbidden PDBs in atlas: {overlap}")
        return True
