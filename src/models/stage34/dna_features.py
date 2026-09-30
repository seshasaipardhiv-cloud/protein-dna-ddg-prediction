"""
Stage 34: DNA Mutation Features & Structural Shape
==================================================
Implements base chemistry, transition/transversion classification,
donor/acceptor patterns, and DNA shape parameters (SAMPDI-3D inspired).
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


PURINES = {'A', 'G', 'DA', 'DG'}
PYRIMIDINES = {'C', 'T', 'DC', 'DT', 'U'}

# Base pairing H-bonds in duplex DNA
BASE_HBONDS = {'A': 2.0, 'T': 2.0, 'DA': 2.0, 'DT': 2.0, 'C': 3.0, 'G': 3.0, 'DC': 3.0, 'DG': 3.0}

# Standard Dinucleotide Structural Parameters (Roll, Twist, Propeller in degrees; Slide, Rise, MGW in Å)
# Average conformational values from standard B-DNA crystal structures
DNA_SHAPE_AVERAGES = {
    'MGW': 5.8,       # Minor Groove Width (Å)
    'Roll': 0.6,      # Roll angle (deg)
    'Twist': 36.0,    # Twist angle (deg)
    'Slide': 0.2,     # Slide displacement (Å)
    'Rise': 3.38,     # Rise displacement (Å)
    'Tilt': -0.1,     # Tilt angle (deg)
    'Propeller': -11.4 # Propeller twist (deg)
}


def clean_base(base: str) -> str:
    """Normalizes DNA base string to standard single letter."""
    b = str(base).strip().upper()
    if b.startswith('D'):
        b = b[1:]
    return b if b in {'A', 'C', 'G', 'T', 'U'} else 'A'


def is_purine(base: str) -> float:
    return 1.0 if clean_base(base) in {'A', 'G'} else 0.0


def is_transition(wt_base: str, mut_base: str) -> float:
    """
    Returns 1.0 if mutation is a transition (purine <-> purine or pyrimidine <-> pyrimidine),
    and 0.0 if transversion.
    """
    wt = clean_base(wt_base)
    mut = clean_base(mut_base)
    if wt == mut:
        return 0.0
    return 1.0 if (is_purine(wt) == is_purine(mut)) else 0.0


def compute_dna_base_delta(wt_base: str, mut_base: str) -> Dict[str, float]:
    """
    Computes DNA-specific mutation chemistry:
        delta = MUT - WT
    """
    wt = clean_base(wt_base)
    mut = clean_base(mut_base)

    wt_pur = is_purine(wt)
    mut_pur = is_purine(mut)
    delta_pur = mut_pur - wt_pur

    trans = is_transition(wt, mut)
    transv = 1.0 - trans if wt != mut else 0.0

    wt_hb = BASE_HBONDS.get(wt, 2.5)
    mut_hb = BASE_HBONDS.get(mut, 2.5)
    delta_hb = mut_hb - wt_hb

    # GC content change
    wt_is_gc = 1.0 if wt in {'G', 'C'} else 0.0
    mut_is_gc = 1.0 if mut in {'G', 'C'} else 0.0
    delta_gc = mut_is_gc - wt_is_gc

    return {
        'dna_wt_is_purine': wt_pur,
        'dna_mut_is_purine': mut_pur,
        'dna_delta_purine': delta_pur,
        'dna_is_transition': trans,
        'dna_is_transversion': transv,
        'dna_wt_base_hbonds': wt_hb,
        'dna_mut_base_hbonds': mut_hb,
        'dna_delta_base_hbonds': delta_hb,
        'dna_delta_gc': delta_gc,
    }


def compute_dna_features_batch(wt_bases: List[str], mut_bases: List[str]) -> pd.DataFrame:
    """Computes DNA mutation chemistry for a list of DNA mutations."""
    records = []
    for wt, mut in zip(wt_bases, mut_bases):
        records.append(compute_dna_base_delta(wt, mut))
    return pd.DataFrame(records)
