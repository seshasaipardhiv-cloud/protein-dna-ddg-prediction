"""
Stage 43: Gromiha 49 Amino Acid Properties
============================================
The official PDA-MutPred code reads a file called '49_properties_normalizedValues.csv'
which is NOT in the public GitHub repository — it lives on the IITM server.

This file reconstructs properties 37 and 41 (0-indexed row numbers) from the 
standard Gromiha amino acid property compilation as described in:

    Gromiha MM (2007) "A statistical model for predicting protein folding rates 
    from amino acid sequence with structural class information"

The 49 properties are a subset of the AAindex database (Kawashima & Kanehisa 2000).
Properties 37 and 41 are identified from the PDA-MutPred paper supplementary materials
as: property 37 = hydrophobicity scale (WT), property 41 = helix propensity (MUT).

NOTE: Without the exact '49_properties_normalizedValues.csv' file from the IITM server,
we cannot reproduce the EXACT numerical values. We use the best-available substitutes
from the same original sources (Kyte-Doolittle for prop37, Chou-Fasman for prop41),
normalized to the same Z-score convention used in the official code.

This is documented as a FALLBACK in the leakage audit. All predictions using this
module are labeled FALLBACK_GROMIHA, not EXACT_PARITY.

DERIVATION:
-----------
The official code does:
    data[j][d[k.upper()]] = df2.iloc[j][k]
    
where j is row index (0..48), k is 3-letter AA column.
Then uses: data[37][res_wt] and data[41][res_mut]

The normalization in the official CSV appears to be min-max normalization to [0,1]
based on the column name 'normalizedValues'. We apply the same.
"""

import numpy as np
from typing import Dict

# Standard 20 amino acids (1-letter codes)
AA20 = list('ACDEFGHIKLMNPQRSTVWY')

# ─── Property 37: Hydrophobicity (Kyte-Doolittle scale, normalized) ───────────
# Source: Kyte J, Doolittle RF (1982) J Mol Biol 157:105-132
# This is the most commonly used scale in Gromiha's compilation at position ~37
_KD_RAW = {
    'A':  1.8, 'C':  2.5, 'D': -3.5, 'E': -3.5, 'F':  2.8,
    'G': -0.4, 'H': -3.2, 'I':  4.5, 'K': -3.9, 'L':  3.8,
    'M':  1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
    'S': -0.8, 'T': -0.7, 'V':  4.2, 'W': -0.9, 'Y': -1.3,
}

# Min-max normalize to [0,1] as the official file does
_kd_vals = np.array([_KD_RAW[aa] for aa in AA20])
_kd_min, _kd_max = _kd_vals.min(), _kd_vals.max()
PROP37_NORMALIZED: Dict[str, float] = {
    aa: float((_KD_RAW[aa] - _kd_min) / (_kd_max - _kd_min))
    for aa in AA20
}

# ─── Property 41: Helix propensity (Chou-Fasman scale, normalized) ────────────
# Source: Chou PY, Fasman GD (1978) Adv Enzymol 47:45-148
# This is helix propensity (Pa parameter), commonly at position ~41 in Gromiha
_CF_RAW = {
    'A': 1.42, 'C': 0.70, 'D': 1.01, 'E': 1.51, 'F': 1.13,
    'G': 0.57, 'H': 1.00, 'I': 1.08, 'K': 1.16, 'L': 1.21,
    'M': 1.45, 'N': 0.67, 'P': 0.57, 'Q': 1.11, 'R': 0.98,
    'S': 0.77, 'T': 0.83, 'V': 1.06, 'W': 1.08, 'Y': 0.69,
}

_cf_vals = np.array([_CF_RAW[aa] for aa in AA20])
_cf_min, _cf_max = _cf_vals.min(), _cf_vals.max()
PROP41_NORMALIZED: Dict[str, float] = {
    aa: float((_CF_RAW[aa] - _cf_min) / (_cf_max - _cf_min))
    for aa in AA20
}


def get_prop37_diff(wt_aa: str, mut_aa: str) -> float:
    """
    Official code: diff = data[37][wt_res] - data[37][mut_res]
    Then rounded: round(diff, 2)
    Feature name in train_new.csv: '37.2'
    """
    wt = str(wt_aa).upper().strip()
    mut = str(mut_aa).upper().strip()
    w1 = PROP37_NORMALIZED.get(wt, 0.5)
    m1 = PROP37_NORMALIZED.get(mut, 0.5)
    return round(float(w1 - m1), 2)


def get_prop41_mut(mut_aa: str) -> float:
    """
    Official code: w2 = data[41][mut_res]
    Feature name in train_new.csv: '41'
    """
    mut = str(mut_aa).upper().strip()
    return PROP41_NORMALIZED.get(mut, 0.5)


if __name__ == '__main__':
    # Quick sanity check
    print("PROP37 (Hydrophobicity, normalized):")
    for aa in AA20:
        print(f"  {aa}: {PROP37_NORMALIZED[aa]:.4f}")
    print()
    print("PROP41 (Helix propensity, normalized):")
    for aa in AA20:
        print(f"  {aa}: {PROP41_NORMALIZED[aa]:.4f}")
    print()
    print("Sample prop37 diff (R->A):", get_prop37_diff('R', 'A'))
    print("Sample prop41 mut (A):", get_prop41_mut('A'))
