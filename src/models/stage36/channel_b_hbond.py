"""
Stage 36: Channel B — Hydrogen-Bond Disruption Channel
======================================================
Isolates hydrogen-bond disruption at the mutation interface:
- H-bonds lost / gained
- Donor / acceptor changes
- Sidechain & backbone H-bond disruption
- DNA base hydrogen-bond changes

STRICT EXCLUSIONS:
- No graph distance shells
- No physicochemical property changes (hydropathy, volume, charge, etc.)
- No dynamics / RIN
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import xgboost as xgb


CHANNEL_B_HBOND_COLS: List[str] = [
    'dna_wt_base_hbonds', 'dna_mut_base_hbonds', 'dna_delta_base_hbonds',
    'hb_sidechain_wt', 'hb_sidechain_mut', 'delta_hb_sidechain',
    'hb_backbone', 'hb_total', 'hb_lost', 'hb_gained',
    'sc_donors_wt', 'sc_donors_mut', 'delta_donors',
    'sc_acceptors_wt', 'sc_acceptors_mut', 'delta_acceptors',
    'is_hb_disrupted',
]


def extract_channel_b_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts exactly the 17 Channel B H-bond features from an input DataFrame."""
    available = [c for c in CHANNEL_B_HBOND_COLS if c in df.columns]
    if len(available) != len(CHANNEL_B_HBOND_COLS):
        missing = set(CHANNEL_B_HBOND_COLS) - set(df.columns)
        raise ValueError(f"Missing {len(missing)} Channel B features: {missing}")
    return df[CHANNEL_B_HBOND_COLS].copy()


class ChannelBHBondModel:
    """
    Predicts residual targets using only H-bond disruption features.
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

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'ChannelBHBondModel':
        X_sub = extract_channel_b_features(X)
        self.feature_names = list(X_sub.columns)
        self.model.fit(X_sub, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_sub = extract_channel_b_features(X)
        return self.model.predict(X_sub)
