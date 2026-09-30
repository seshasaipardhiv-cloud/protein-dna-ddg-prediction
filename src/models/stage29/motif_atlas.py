"""
Stage 29: Interaction Motif Atlas
==================================
Constructs and maintains the training-only interaction patch database.

Strict Leakage Rules:
    1. Zero benchmark complexes ever enter the atlas.
    2. In cross-validation, an atlas is constructed strictly from the
       training split of the specific fold.
    3. Provides categorical motif hashing for discrete motif clustering.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .patch_signature import PatchSignature


@dataclass
class AtlasEntry:
    entry_id: int
    mutation_key: str
    pdb_id: str
    chain_id: str
    pos: int
    wt_entity: str
    mut_entity: str
    is_dna_mutation: bool
    ddg: float
    ddg_std: float
    observation_count: int
    fold: int
    signature: PatchSignature
    motif_hash: str
    protein_family: str = "UNKNOWN"
    dna_motif: str = "UNKNOWN"


def compute_motif_hash(sig: PatchSignature, wt_entity: str, mut_entity: str) -> str:
    """
    Computes a discrete categorical motif hash:
        <WT_MUT_CHEM>_<BASE_CLASS>_<CONTACT_CLASS>_<GEOM_CLASS>
    """
    # 1. WT -> MUT chemistry transition
    delta_charge = int(np.round(sig.mutation_delta_vec[0]))
    delta_vol = "VOL+" if sig.mutation_delta_vec[1] > 0.2 else ("VOL-" if sig.mutation_delta_vec[1] < -0.2 else "VOL0")
    chem_tag = f"Q{delta_charge:+d}_{delta_vol}"

    # 2. DNA base / context class
    is_purine = bool(sig.dna_vec[0] > 0.5)
    base_tag = "PUR" if is_purine else "PYR"

    # 3. Contact topology class
    contacts_5A = int(np.round(sig.cross_partner_vec[6] * 10.0))
    if contacts_5A <= 2:
        contact_tag = "LOW_CONT"
    elif contacts_5A <= 6:
        contact_tag = "MED_CONT"
    else:
        contact_tag = "HIGH_CONT"

    # 4. Interface distance class
    dist = sig.cross_partner_vec[7] * 10.0
    if dist < 4.0:
        dist_tag = "CORE"
    elif dist < 8.0:
        dist_tag = "INTERFACE"
    else:
        dist_tag = "RIM"

    return f"{chem_tag}_{base_tag}_{contact_tag}_{dist_tag}"


class InteractionMotifAtlas:
    """
    Interaction Motif Atlas constructed exclusively from training complexes.
    """
    def __init__(self, fold_id: int = -1, name: str = "TrainingAtlas"):
        self.fold_id = fold_id
        self.name = name
        self.entries: List[AtlasEntry] = []
        self.pdb_set: Set[str] = set()
        self.mutation_keys: Set[str] = set()
        self.motif_index: Dict[str, List[int]] = {}

    def add_entry(
        self,
        mutation_key: str,
        pdb_id: str,
        chain_id: str,
        pos: int,
        wt_entity: str,
        mut_entity: str,
        is_dna_mutation: bool,
        ddg: float,
        ddg_std: float,
        observation_count: int,
        fold: int,
        signature: PatchSignature,
        protein_family: str = "UNKNOWN",
        dna_motif: str = "UNKNOWN",
    ):
        """
        Adds a validated patch to the atlas.
        """
        idx = len(self.entries)
        motif_h = compute_motif_hash(signature, wt_entity, mut_entity)

        entry = AtlasEntry(
            entry_id=idx,
            mutation_key=mutation_key,
            pdb_id=pdb_id,
            chain_id=chain_id,
            pos=pos,
            wt_entity=wt_entity,
            mut_entity=mut_entity,
            is_dna_mutation=is_dna_mutation,
            ddg=float(ddg),
            ddg_std=float(ddg_std) if pd_not_nan(ddg_std) else 0.0,
            observation_count=int(observation_count) if observation_count > 0 else 1,
            fold=fold,
            signature=signature,
            motif_hash=motif_h,
            protein_family=protein_family,
            dna_motif=dna_motif,
        )
        self.entries.append(entry)
        self.pdb_set.add(pdb_id.upper())
        self.mutation_keys.add(mutation_key)

        if motif_h not in self.motif_index:
            self.motif_index[motif_h] = []
        self.motif_index[motif_h].append(idx)

    def __len__(self) -> int:
        return len(self.entries)

    def get_signatures(self) -> List[PatchSignature]:
        return [e.signature for e in self.entries]

    def verify_isolation(self, forbidden_pdbs: Set[str]) -> bool:
        """
        Asserts zero overlap with forbidden (e.g. benchmark or validation) PDB IDs.
        """
        forbidden_upper = {p.upper() for p in forbidden_pdbs}
        overlap = self.pdb_set & forbidden_upper
        if len(overlap) > 0:
            raise ValueError(f"LEAKAGE DETECTED in atlas: {len(overlap)} forbidden PDBs: {overlap}")
        return True


def pd_not_nan(val) -> bool:
    try:
        return bool(not np.isnan(val))
    except Exception:
        return True
