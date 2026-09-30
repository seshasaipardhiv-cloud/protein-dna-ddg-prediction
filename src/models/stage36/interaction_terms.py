"""
Stage 36: Physical Interaction Terms
====================================
Implements Sections 27 and 28:
- Graph × Chemistry interaction: graph_norm_5A × delta_volume, delta_hydropathy, delta_charge, delta_polarity
- Chemistry × H-bond interaction: delta_polarity × hb_lost, delta_charge × delta_hb_sidechain
Kept compact and interpretable (no explosive feature expansion).
"""

from typing import List, Tuple
import pandas as pd
import numpy as np


def build_graph_chemistry_interactions(df_mcsm: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs a compact set of second-order interaction terms between
    spatial contact shells and mutation physicochemical changes (Section 28).
    """
    df_inter = pd.DataFrame(index=df_mcsm.index)
    
    contact_shell = df_mcsm['graph_norm_5A']
    df_inter['inter_shell5A_x_delta_vol'] = contact_shell * df_mcsm['delta_volume']
    df_inter['inter_shell5A_x_delta_hydro'] = contact_shell * df_mcsm['delta_hydropathy']
    df_inter['inter_shell5A_x_delta_charge'] = contact_shell * df_mcsm['delta_charge']
    df_inter['inter_shell5A_x_delta_pol'] = contact_shell * df_mcsm['delta_polarity']
    
    return df_inter


def build_chemistry_hbond_interactions(df_mcsm: pd.DataFrame, df_pda: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs a single interpretable interaction block between
    physicochemical shifts and hydrogen-bond disruption (Section 27).
    """
    df_inter = pd.DataFrame(index=df_mcsm.index)
    
    df_inter['inter_delta_pol_x_hb_lost'] = df_mcsm['delta_polarity'] * df_pda['hb_lost']
    df_inter['inter_delta_charge_x_delta_hb'] = df_mcsm['delta_charge'] * df_pda['delta_hb_sidechain']
    df_inter['inter_delta_hydro_x_hb_disrupt'] = df_mcsm['delta_hydropathy'] * df_pda['is_hb_disrupted']
    
    return df_inter
