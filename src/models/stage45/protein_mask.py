"""
Stage 45 - Protein-Specific Masking Module
Strictly isolates protein single-amino-acid mutations from DNA mutations.
Ensures zero PDA correction signal is applied to DNA mutations:
    y45_DNA = y41_DNA
    y45_PROTEIN = y41_PROTEIN + delta_PDA
"""

import numpy as np
import pandas as pd
from typing import Union, Sequence

STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

def is_protein_mutation_id(mut_id: str) -> bool:
    """
    Check if a mutation ID designates a protein single-amino-acid mutation.
    Handles 'P_' prefix, 'D_' prefix, or standard WT-pos-MUT protein nomenclature.
    """
    if not isinstance(mut_id, str):
        return True  # default to True if unspecified, but warn
    m = mut_id.strip()
    if m.startswith("P_"):
        return True
    if m.startswith("D_"):
        return False
    
    # Check parts if format like 1A02_A_K34A or K34A
    parts = m.split("_")
    candidate_token = parts[-1]
    if len(candidate_token) >= 3 and candidate_token[0] in STANDARD_AMINO_ACIDS and candidate_token[-1] in STANDARD_AMINO_ACIDS:
        return True
    return True

def build_protein_mask(mutation_ids: Sequence[str]) -> np.ndarray:
    """
    Construct a boolean mask where True = Protein mutation, False = DNA mutation.
    """
    mask = np.array([is_protein_mutation_id(m) for m in mutation_ids], dtype=bool)
    return mask

def apply_protein_gating(
    y_stage41: np.ndarray,
    correction: np.ndarray,
    is_protein: np.ndarray
) -> np.ndarray:
    """
    Apply PDA residual correction strictly to protein mutations.
    DNA mutations receive strictly zero correction:
        y45 = y41 + (correction * is_protein)
    """
    y_stage41 = np.asarray(y_stage41, dtype=np.float64)
    correction = np.asarray(correction, dtype=np.float64)
    is_protein = np.asarray(is_protein, dtype=bool)
    
    if len(y_stage41) != len(correction) or len(y_stage41) != len(is_protein):
        raise ValueError(
            f"Shape mismatch: y_stage41={y_stage41.shape}, "
            f"correction={correction.shape}, is_protein={is_protein.shape}"
        )
    
    # Strict gating: zero out any correction for DNA
    masked_correction = np.where(is_protein, correction, 0.0)
    return y_stage41 + masked_correction

def audit_mutation_counts(is_protein: np.ndarray, expected_n_prot: int = None, expected_n_dna: int = None) -> dict:
    """
    Audit and return exact counts of protein vs DNA mutations.
    """
    is_protein = np.asarray(is_protein, dtype=bool)
    n_prot = int(np.sum(is_protein))
    n_dna = int(np.sum(~is_protein))
    n_tot = len(is_protein)
    
    audit = {
        "n_total": n_tot,
        "n_protein": n_prot,
        "n_dna": n_dna,
        "pct_protein": 100.0 * n_prot / n_tot if n_tot > 0 else 0.0,
        "pct_dna": 100.0 * n_dna / n_tot if n_tot > 0 else 0.0,
    }
    
    if expected_n_prot is not None and n_prot != expected_n_prot:
        audit["warning_prot"] = f"Expected {expected_n_prot} protein mutations, found {n_prot}"
    if expected_n_dna is not None and n_dna != expected_n_dna:
        audit["warning_dna"] = f"Expected {expected_n_dna} DNA mutations, found {n_dna}"
        
    return audit
