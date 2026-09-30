"""
Stage 42: Paper's Category Stratification & Specialist Models
============================================================
Implements Section 5 category stratification:
  1. DNA Strand Type: Double-stranded (dsDNA) vs Single-stranded (ssDNA)
  2. Protein Functional Class: Regulatory vs Other (Enzyme / Structural)

Provides stratified training, prediction, and routing.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from .paper_model import PaperXGBoostModel, create_paper_model


class CategoryStratifiedModel:
    """
    Fits separate paper-style models for each category (e.g. dsDNA vs ssDNA, or regulatory vs enzyme).
    Routes test samples to their respective category specialist.
    Falls back to a global model if category sample count is below min_samples.
    """
    def __init__(
        self,
        category_col: str,
        base_model_type: str = 'xgboost',
        min_samples: int = 20,
        **model_kwargs
    ):
        self.category_col = category_col
        self.base_model_type = base_model_type
        self.min_samples = min_samples
        self.model_kwargs = model_kwargs
        
        self.specialists: Dict[str, Any] = {}
        self.global_model: Any = None
        self.categories: List[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray, categories: pd.Series) -> 'CategoryStratifiedModel':
        y_arr = np.asarray(y, dtype=np.float32)
        cats = categories.astype(str).str.strip().str.title().values
        self.categories = list(np.unique(cats))
        
        # Fit global fallback model
        self.global_model = create_paper_model(self.base_model_type, **self.model_kwargs)
        self.global_model.fit(X, y_arr)
        
        # Fit specialist models per category
        for cat in self.categories:
            mask = (cats == cat)
            if np.sum(mask) >= self.min_samples:
                spec = create_paper_model(self.base_model_type, **self.model_kwargs)
                spec.fit(X[mask], y_arr[mask])
                self.specialists[cat] = spec
            else:
                self.specialists[cat] = self.global_model
                
        return self

    def predict(self, X: pd.DataFrame, categories: pd.Series) -> np.ndarray:
        preds = np.zeros(len(X), dtype=np.float32)
        cats = categories.astype(str).str.strip().str.title().values
        
        for cat in np.unique(cats):
            mask = (cats == cat)
            if cat in self.specialists:
                preds[mask] = self.specialists[cat].predict(X[mask])
            else:
                preds[mask] = self.global_model.predict(X[mask])
                
        return preds
