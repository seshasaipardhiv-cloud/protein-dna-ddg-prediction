"""
Stage 36: Gating and Support Analysis
=====================================
Implements target-free gating mechanisms evaluated in Sections 23, 24, and 31:
1. H-bond presence gating (Section 23): If no H-bond exists at mutation site, shrink p_B
2. Contact-density gating (Section 24): Bounded monotonic scaling based on interface density
3. Confidence shrinkage modes (Section 31): 'none', 'conservative', 'support_based'
"""

from typing import Optional
import numpy as np
import pandas as pd


def apply_hbond_presence_gate(
    p_B: np.ndarray,
    df_hbond: pd.DataFrame,
    shrink_factor_absent: float = 0.2,
) -> np.ndarray:
    """
    Section 23: Target-free H-bond presence gate.
    If no H-bond change or interaction exists, shrinks Channel B correction toward 0.
    """
    has_hbond = (
        (df_hbond['hb_total'].values > 0) |
        (df_hbond['is_hb_disrupted'].values > 0) |
        (np.abs(df_hbond['delta_hb_sidechain'].values) > 0)
    ).astype(float)
    
    # Gate: 1.0 if present, shrink_factor_absent if absent
    gate = has_hbond + (1.0 - has_hbond) * shrink_factor_absent
    return p_B * gate


def apply_contact_density_gate(
    p_A: np.ndarray,
    df_mcsm: pd.DataFrame,
    density_col: str = 'graph_norm_5A',
) -> np.ndarray:
    """
    Section 24: Bounded monotonic contact-density gate.
    Mutations with zero interface contact receive damped corrections.
    """
    density = df_mcsm[density_col].values
    # Monotonic bounded gate between 0.5 and 1.0
    gate = 0.5 + 0.5 * (density / (density + np.median(density) + 1e-6))
    return p_A * np.clip(gate, 0.5, 1.0)


def apply_confidence_gate_suite(
    p_A: np.ndarray,
    p_B: np.ndarray,
    df_mcsm: pd.DataFrame,
    df_pda: pd.DataFrame,
    gate_mode: str = 'none',
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluates confidence gating modes (Section 31):
    - 'none': default (no gating)
    - 'conservative': soft presence gating
    - 'support_based': contact-density + presence gating
    """
    mode = gate_mode.lower().strip()
    if mode == 'none':
        return p_A.copy(), p_B.copy()
    
    elif mode == 'conservative':
        p_B_gated = apply_hbond_presence_gate(p_B, df_pda, shrink_factor_absent=0.5)
        return p_A.copy(), p_B_gated
        
    elif mode == 'support_based':
        p_A_gated = apply_contact_density_gate(p_A, df_mcsm)
        p_B_gated = apply_hbond_presence_gate(p_B, df_pda, shrink_factor_absent=0.2)
        return p_A_gated, p_B_gated
        
    else:
        raise ValueError(f"Unknown gate mode: {gate_mode}")
