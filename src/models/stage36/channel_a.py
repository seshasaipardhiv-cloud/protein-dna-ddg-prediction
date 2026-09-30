"""
Stage 36: Channel A — Graph Shells + Physicochemical Core
=========================================================
Isolates the dominant physical mechanism from Stage 35:
1. Multi-scale distance-shell signatures (15 features from mmCSM)
2. Mutation physicochemical property changes (26 features)

STRICT EXCLUSIONS:
- No H-bond features
- No Residue Interaction Network (RIN) topology
- No dynamics/normal modes
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import xgboost as xgb


CHANNEL_A_GRAPH_SHELLS: List[str] = [
    'graph_norm_5A', 'graph_norm_10A', 'graph_norm_15A', 'graph_norm_20A',
    'graph_grad_5_10', 'graph_grad_10_15', 'graph_grad_15_20',
    'graph_z5_0', 'graph_z5_1', 'graph_z5_2', 'graph_z5_3',
    'graph_z10_0', 'graph_z10_1', 'graph_z10_2', 'graph_z10_3',
]

CHANNEL_A_PHYSICOCHEMICAL: List[str] = [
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

CHANNEL_A_ALL_COLS: List[str] = CHANNEL_A_GRAPH_SHELLS + CHANNEL_A_PHYSICOCHEMICAL


def extract_channel_a_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts exactly the 41 Channel A features from an input DataFrame."""
    available = [c for c in CHANNEL_A_ALL_COLS if c in df.columns]
    if len(available) != len(CHANNEL_A_ALL_COLS):
        missing = set(CHANNEL_A_ALL_COLS) - set(df.columns)
        raise ValueError(f"Missing {len(missing)} Channel A features: {missing}")
    return df[CHANNEL_A_ALL_COLS].copy()


class ChannelAModel:
    """
    Predicts residual targets using only Graph Shells and Physicochemical features.
    Configured as a shallow regularized tree model to prevent overfitting.
    """
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.03,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'ChannelAModel':
        X_sub = extract_channel_a_features(X)
        self.feature_names = list(X_sub.columns)
        self.model.fit(X_sub, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_sub = extract_channel_a_features(X)
        return self.model.predict(X_sub)
