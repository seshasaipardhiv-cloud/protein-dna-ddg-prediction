"""
Stage 44: Inference Engine for Official PDA-MutPred.
"""

import os
import pandas as pd
import numpy as np
from .official_pipeline import PDAMutPredOfficial

_CACHED_MODEL = None

def get_fitted_model(train_path=None):
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if train_path is None:
            train_path = os.path.join(
                os.path.dirname(__file__), '..', '..', '..', 'data', 'stage44_official', 'train_new.csv'
            )
        df = pd.read_csv(train_path, low_memory=False)
        model = PDAMutPredOfficial()
        model.fit_from_dataframe(df)
        _CACHED_MODEL = model
    return _CACHED_MODEL

def predict_dataframe(df: pd.DataFrame) -> np.ndarray:
    model = get_fitted_model()
    return model.predict(df)
