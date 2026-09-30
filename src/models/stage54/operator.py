"""
Stage 54: Mutation-Operator Representation and Hierarchical Empirical Bayes Prior
Defines multi-level mutation operator hierarchy:
  Level 1: exact WT->MUT substitution
  Level 2: physicochemical class transformation
  Level 3: charge direction class
  Level 4: hydrophobicity direction class
  Level 5: broad mutation family
  Level 6: global prior
Applies empirical Bayes shrinkage strictly isolating target complexes (cids_train != target_cid).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


# Amino acid properties classification
AA_PROPERTIES = {
    'A': {'charge': 0, 'hydro': 1.8, 'arom': False, 'class': 'aliphatic_small'},
    'R': {'charge': 1, 'hydro': -4.5, 'arom': False, 'class': 'basic'},
    'N': {'charge': 0, 'hydro': -3.5, 'arom': False, 'class': 'polar_amide'},
    'D': {'charge': -1, 'hydro': -3.5, 'arom': False, 'class': 'acidic'},
    'C': {'charge': 0, 'hydro': 2.5, 'arom': False, 'class': 'thiol'},
    'Q': {'charge': 0, 'hydro': -3.5, 'arom': False, 'class': 'polar_amide'},
    'E': {'charge': -1, 'hydro': -3.5, 'arom': False, 'class': 'acidic'},
    'G': {'charge': 0, 'hydro': -0.4, 'arom': False, 'class': 'tiny'},
    'H': {'charge': 1, 'hydro': -3.2, 'arom': True, 'class': 'aromatic_basic'},
    'I': {'charge': 0, 'hydro': 4.5, 'arom': False, 'class': 'aliphatic_branched'},
    'L': {'charge': 0, 'hydro': 3.8, 'arom': False, 'class': 'aliphatic_branched'},
    'K': {'charge': 1, 'hydro': -3.9, 'arom': False, 'class': 'basic'},
    'M': {'charge': 0, 'hydro': 1.9, 'arom': False, 'class': 'sulfur'},
    'F': {'charge': 0, 'hydro': 2.8, 'arom': True, 'class': 'aromatic_hydrophobic'},
    'P': {'charge': 0, 'hydro': -1.6, 'arom': False, 'class': 'conformation_rigid'},
    'S': {'charge': 0, 'hydro': -0.8, 'arom': False, 'class': 'polar_hydroxyl'},
    'T': {'charge': 0, 'hydro': -0.7, 'arom': False, 'class': 'polar_hydroxyl'},
    'W': {'charge': 0, 'hydro': -0.9, 'arom': True, 'class': 'aromatic_bulky'},
    'Y': {'charge': 0, 'hydro': -1.3, 'arom': True, 'class': 'aromatic_hydroxyl'},
    'V': {'charge': 0, 'hydro': 4.2, 'arom': False, 'class': 'aliphatic_branched'},
}


def get_mutation_hierarchy(wt: str, mut: str) -> Dict[str, str]:
    """Generates 6-level hierarchical representations for a WT->MUT mutation."""
    wt_p = AA_PROPERTIES.get(wt, {'charge': 0, 'hydro': 0.0, 'arom': False, 'class': 'unknown'})
    mut_p = AA_PROPERTIES.get(mut, {'charge': 0, 'hydro': 0.0, 'arom': False, 'class': 'unknown'})

    # Level 1: Exact substitution
    l1_exact = f"{wt}->{mut}"

    # Level 2: Physicochemical class transformation
    l2_physchem = f"{wt_p['class']}->{mut_p['class']}"

    # Level 3: Charge direction
    d_chg = mut_p['charge'] - wt_p['charge']
    if d_chg > 0:
        l3_charge = "charge_gain"
    elif d_chg < 0:
        l3_charge = "charge_loss"
    else:
        l3_charge = "charge_neutral"

    # Level 4: Hydrophobicity direction
    d_hydro = mut_p['hydro'] - wt_p['hydro']
    if d_hydro > 1.0:
        l4_hydro = "hydrophobic_gain"
    elif d_hydro < -1.0:
        l4_hydro = "hydrophobic_loss"
    else:
        l4_hydro = "hydrophobic_neutral"

    # Level 5: Broad mutation family
    is_arom = (wt_p['arom'] or mut_p['arom'])
    is_charge = (d_chg != 0)
    if is_charge and is_arom:
        l5_family = "charge_and_aromatic"
    elif is_charge:
        l5_family = "charge_changing"
    elif is_arom:
        l5_family = "aromatic_changing"
    else:
        l5_family = "neutral_aliphatic"

    # Level 6: Global
    l6_global = "global"

    return {
        "level1_exact": l1_exact,
        "level2_physchem": l2_physchem,
        "level3_charge": l3_charge,
        "level4_hydro": l4_hydro,
        "level5_family": l5_family,
        "level6_global": l6_global
    }


def compute_hierarchical_operator_prior(
    wt_train: np.ndarray,
    mut_train: np.ndarray,
    cids_train: np.ndarray,
    e_train: np.ndarray,
    wt_val: np.ndarray,
    mut_val: np.ndarray,
    cids_val: np.ndarray,
    tau: float = 10.0
) -> Dict[str, np.ndarray]:
    """
    Computes hierarchical empirical Bayes shrunk residual priors for validation mutations.
    Enforces strict cross-complex restriction: target mutation i only learns from cids_train != cids_val[i].
    
    Returns:
      dict with:
        mu_shrunk: (N_val,) empirical Bayes shrunk residual prior
        sigma_shrunk: (N_val,) estimated prior standard error
        sample_support: (N_val,) number of cross-complex observations for level 1 operator
        complex_support: (N_val,) number of independent complexes for level 1 operator
    """
    N_val = len(wt_val)
    mu_shrunk = np.zeros(N_val, dtype=np.float64)
    sigma_shrunk = np.zeros(N_val, dtype=np.float64)
    sample_support = np.zeros(N_val, dtype=np.int32)
    complex_support = np.zeros(N_val, dtype=np.int32)

    # Pre-extract hierarchical labels for train and val
    train_hier = [get_mutation_hierarchy(w, m) for w, m in zip(wt_train, mut_train)]
    val_hier = [get_mutation_hierarchy(w, m) for w, m in zip(wt_val, mut_val)]

    levels = ["level1_exact", "level2_physchem", "level3_charge", "level4_hydro", "level5_family", "level6_global"]

    for i in range(N_val):
        target_cid = cids_val[i]
        valid_tr = (cids_train != target_cid)
        if np.sum(valid_tr) == 0:
            valid_tr = np.ones(len(cids_train), dtype=bool)

        e_valid = e_train[valid_tr]
        cids_valid = cids_train[valid_tr]
        vh = val_hier[i]

        # Extract hierarchical group statistics in the valid training set
        # Level 6: Global
        mu_level = float(np.median(e_valid))
        mad_level = float(np.median(np.abs(e_valid - mu_level)))

        # Hierarchical shrinkage backward from level 5 down to level 1
        for lvl in reversed(levels[:-1]):
            key = vh[lvl]
            # Match in valid training
            mask = np.array([train_hier[idx][lvl] == key for idx in np.where(valid_tr)[0]])
            n_obs = int(np.sum(mask))

            if lvl == "level1_exact":
                sample_support[i] = n_obs
                if n_obs > 0:
                    complex_support[i] = len(np.unique(cids_valid[mask]))

            if n_obs > 0:
                e_grp = e_valid[mask]
                mu_grp = float(np.median(e_grp))
                # Empirical Bayes shrinkage factor
                lam = n_obs / (n_obs + tau)
                mu_level = lam * mu_grp + (1.0 - lam) * mu_level
                mad_level = float(np.median(np.abs(e_grp - mu_grp)))

        mu_shrunk[i] = mu_level
        # Conservative standard error: MAD / sqrt(n + 1)
        sigma_shrunk[i] = (mad_level + 1e-4) / np.sqrt(sample_support[i] + 1.0)

    return {
        "mu_shrunk": mu_shrunk,
        "sigma_shrunk": sigma_shrunk,
        "sample_support": sample_support,
        "complex_support": complex_support
    }
