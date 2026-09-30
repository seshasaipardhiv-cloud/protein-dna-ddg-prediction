"""
Stage 35: mmCSM Feature Block Decomposition
===========================================
Partitions the 57 mmCSM-NA feature matrix into distinct physical & structural blocks:
1. Graph Topology & Shell Distance Signatures (15 features)
2. Conformational Dynamics & Flexibility (4 features)
3. Physicochemical Mutation Environment (26 features)
4. Residue Interaction Network (RIN) & Energetics (11 features)
5. Nucleic Acid Substrate Type (1 feature)
"""

from typing import Dict, List, Tuple, Any, Optional
import pandas as pd


GRAPH_COLS: List[str] = [
    'graph_norm_5A', 'graph_norm_10A', 'graph_norm_15A', 'graph_norm_20A',
    'graph_grad_5_10', 'graph_grad_10_15', 'graph_grad_15_20',
    'graph_z5_0', 'graph_z5_1', 'graph_z5_2', 'graph_z5_3',
    'graph_z10_0', 'graph_z10_1', 'graph_z10_2', 'graph_z10_3',
]

DYNAMICS_COLS: List[str] = [
    'sidechain_rmsd', 'local_flexibility', 'nm_fluctuation_proxy', 'delta_vibrational_entropy',
]

NETWORK_COLS: List[str] = [
    'rin_degree', 'rin_closeness', 'rin_betweenness', 'is_network_hub',
    'delta_vdw_energy', 'delta_elec_energy', 'e_contact_potential',
    'total_delta_energy', 'raw_severe_clashes', 'relaxed_severe_clashes',
    'delta_severe_clashes',
]

PHYSICOCHEMICAL_COLS: List[str] = [
    'wt_hydropathy', 'mut_hydropathy', 'delta_hydropathy',
    'wt_polarity', 'mut_polarity', 'delta_polarity',
    'wt_volume', 'mut_volume', 'delta_volume',
    'wt_charge', 'mut_charge', 'delta_charge',
    'wt_pI', 'mut_pI', 'delta_pI',
    'wt_mw', 'mut_mw', 'delta_mw',
    'wt_aromatic', 'mut_aromatic', 'delta_aromatic',
    'delta_cf_helix', 'delta_cf_sheet', 'blosum62_score',
    'is_to_alanine', 'is_from_alanine',
]

NUCLEIC_COLS: List[str] = ['is_dna']


def get_feature_block(df: pd.DataFrame, block_name: str) -> pd.DataFrame:
    """
    Extracts a specified feature block from the full mmCSM feature DataFrame.
    
    Supported block_name:
        - 'graph': 15 shell distance signature features
        - 'dynamics': 4 flexibility and normal mode features
        - 'network': 11 residue interaction network features
        - 'physicochemical': 26 mutation property features
        - 'graph_dynamics': 19 features
        - 'graph_network': 26 features
        - 'graph_physicochemical': 41 features
        - 'network_physicochemical': 37 features
        - 'full': all 57 features
    """
    name = block_name.lower().strip()
    available = set(df.columns)
    
    if name == 'graph':
        cols = [c for c in GRAPH_COLS if c in available]
    elif name == 'dynamics':
        cols = [c for c in DYNAMICS_COLS if c in available]
    elif name == 'network':
        cols = [c for c in NETWORK_COLS if c in available]
    elif name == 'physicochemical':
        cols = [c for c in PHYSICOCHEMICAL_COLS if c in available]
    elif name in ('graph_dynamics', 'graph+dynamics'):
        cols = [c for c in GRAPH_COLS + DYNAMICS_COLS if c in available]
    elif name in ('graph_network', 'graph+network'):
        cols = [c for c in GRAPH_COLS + NETWORK_COLS if c in available]
    elif name in ('graph_physicochemical', 'graph+physicochemical'):
        cols = [c for c in GRAPH_COLS + PHYSICOCHEMICAL_COLS if c in available]
    elif name in ('network_physicochemical', 'network+physicochemical'):
        cols = [c for c in NETWORK_COLS + PHYSICOCHEMICAL_COLS if c in available]
    elif name == 'full':
        cols = list(df.columns)
    else:
        raise ValueError(f"Unknown feature block name: {block_name}")
        
    return df[cols].copy()
