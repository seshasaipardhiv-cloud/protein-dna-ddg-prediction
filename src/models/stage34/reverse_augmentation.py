"""
Stage 34: Reverse-Mutation Augmentation (mmCSM-NA Inspired)
===========================================================
Generates exact thermodynamic reverse mutations (B -> A with y = -y_orig)
strictly within training folds, ensuring zero fold leakage.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


def augment_features_reverse(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Creates mmCSM-NA inspired reverse mutations for a training dataset.
    
    For each original mutation:
        - Target: y_rev = -y_orig
        - Delta features: col_rev = -col_orig (for any column containing 'delta')
        - WT/MUT endpoint features: swapped (e.g., wt_volume <-> mut_volume)
        - Non-delta features (e.g., total contacts, SASA complex): preserved
    
    Guarantees:
        - All parent IDs and augmentation flags are explicitly tracked.
        - Fold isolation: MUST be applied ONLY to the training subset of a fold.
    """
    N = len(X_df)
    cols = list(X_df.columns)

    # Identify columns to negate vs swap
    delta_cols = [c for c in cols if 'delta' in c.lower() or c in ['blosum62_score']]
    
    swap_pairs = []
    # Identify wt/mut pairs to swap
    for c in cols:
        if c.startswith('wt_'):
            mut_c = 'mut_' + c[3:]
            if mut_c in cols:
                swap_pairs.append((c, mut_c))

    # Generate reversed feature rows
    X_rev = X_df.copy()

    # 1. Negate all delta features
    for c in delta_cols:
        if c in X_rev.columns:
            X_rev[c] = -X_rev[c]

    # 2. Swap WT and MUT properties
    for wt_c, mut_c in swap_pairs:
        tmp = X_rev[wt_c].copy()
        X_rev[wt_c] = X_rev[mut_c]
        X_rev[mut_c] = tmp

    # 3. Invert alanine scan indicators
    if 'is_to_alanine' in X_rev.columns and 'is_from_alanine' in X_rev.columns:
        tmp = X_rev['is_to_alanine'].copy()
        X_rev['is_to_alanine'] = X_rev['is_from_alanine']
        X_rev['is_from_alanine'] = tmp

    # 4. Invert targets
    y_rev = -np.asarray(y, dtype=np.float64)

    # 5. Metadata tracking
    if meta_df is not None:
        meta_orig = meta_df.copy()
        meta_orig['is_augmented'] = False
        meta_orig['parent_id'] = np.arange(N)

        meta_rev = meta_df.copy()
        meta_rev['is_augmented'] = True
        meta_rev['parent_id'] = np.arange(N)
        # Swap WT and MUT entities in metadata if available
        if 'wild_type' in meta_rev.columns and 'mutant' in meta_rev.columns:
            wt_tmp = meta_rev['wild_type'].copy()
            meta_rev['wild_type'] = meta_rev['mutant']
            meta_rev['mutant'] = wt_tmp
        if 'wt_entity' in meta_rev.columns and 'mut_entity' in meta_rev.columns:
            wt_tmp = meta_rev['wt_entity'].copy()
            meta_rev['wt_entity'] = meta_rev['mut_entity']
            meta_rev['mut_entity'] = wt_tmp

        meta_combined = pd.concat([meta_orig, meta_rev], ignore_index=True)
    else:
        meta_combined = pd.DataFrame({
            'is_augmented': [False] * N + [True] * N,
            'parent_id': list(range(N)) + list(range(N)),
        })

    X_combined = pd.concat([X_df, X_rev], ignore_index=True)
    y_combined = np.concatenate([y, y_rev])

    return X_combined, y_combined, meta_combined


def verify_fold_isolation(
    train_parent_ids: np.ndarray,
    val_indices: np.ndarray,
) -> bool:
    """
    Verifies that no validation index is the parent of any augmented row in the training set.
    """
    val_set = set(val_indices)
    overlap = val_set.intersection(set(train_parent_ids))
    return len(overlap) == 0
