"""
Stage 41 - Single-Candidate Residual Stacking & Orthogonality Diagnostics
Fits conservative linear models e36 ~ alpha * c_k strictly on training OOF folds.
Guarantees zero benchmark label contact during fitting.
"""

import numpy as np
from sklearn.linear_model import Ridge, HuberRegressor
from scipy.optimize import minimize_scalar

def compute_oof_orthogonality(c_oof, e36_oof):
    """
    Computes OOF-only quantities:
      - Pearson corr(c_k, e36)
      - OLS slope of e36 on c_k
      - R² of e36 explained by c_k
    """
    c = np.asarray(c_oof, dtype=np.float64)
    e = np.asarray(e36_oof, dtype=np.float64)
    
    std_c = np.std(c)
    std_e = np.std(e)
    if std_c < 1e-12 or std_e < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(c, e)[0, 1])
        
    denom = np.sum(c ** 2)
    if denom < 1e-12:
        slope = 0.0
    else:
        slope = float(np.sum(c * e) / denom)
        
    sse_base = np.sum(e ** 2)
    sse_fit = np.sum((e - slope * c) ** 2)
    var_explained = float(1.0 - sse_fit / sse_base) if sse_base > 1e-12 else 0.0
    
    return {
        "oof_correlation": corr,
        "oof_regression_slope": slope,
        "oof_variance_explained": var_explained,
        "n_samples": len(c),
    }

class SingleCandidateStacker:
    """
    Fits y_stack = y36 + alpha * c
    Allowed models:
      - 'scalar': alpha * c (unconstrained or bounded)
      - 'bounded_scalar': alpha * c with |alpha| <= max_alpha
      - 'intercept_scalar': intercept + alpha * c
      - 'ridge': Ridge(alpha=lambda) with <= 2 coefficients
      - 'huber': Huber robust linear combiner
    """
    def __init__(self, model_type="bounded_scalar", max_alpha=0.10, ridge_alpha=1.0):
        self.model_type = model_type
        self.max_alpha = max_alpha
        self.ridge_alpha = ridge_alpha
        self.alpha_ = 0.0
        self.intercept_ = 0.0

    def fit(self, c_train, e_train):
        """Fit on training fold residuals e = y_true - y_s36."""
        c = np.asarray(c_train, dtype=np.float64)
        e = np.asarray(e_train, dtype=np.float64)
        
        if self.model_type == "scalar":
            denom = np.sum(c ** 2)
            self.alpha_ = float(np.sum(c * e) / denom) if denom > 1e-12 else 0.0
            self.intercept_ = 0.0
            
        elif self.model_type == "bounded_scalar":
            # Direct bounded scalar fit
            def loss(a):
                return np.mean((e - a * c) ** 2)
            res = minimize_scalar(loss, bounds=(-self.max_alpha, self.max_alpha), method="bounded")
            self.alpha_ = float(res.x)
            self.intercept_ = 0.0
            
        elif self.model_type == "intercept_scalar":
            X = np.column_stack([np.ones_like(c), c])
            coeffs, _, _, _ = np.linalg.lstsq(X, e, rcond=None)
            self.intercept_ = float(coeffs[0])
            self.alpha_ = float(coeffs[1])
            if self.max_alpha is not None:
                self.alpha_ = float(np.clip(self.alpha_, -self.max_alpha, self.max_alpha))
                
        elif self.model_type == "ridge":
            reg = Ridge(alpha=self.ridge_alpha, fit_intercept=False)
            reg.fit(c[:, None], e)
            self.alpha_ = float(reg.coef_[0])
            if self.max_alpha is not None:
                self.alpha_ = float(np.clip(self.alpha_, -self.max_alpha, self.max_alpha))
            self.intercept_ = 0.0
            
        elif self.model_type == "huber":
            huber = HuberRegressor(fit_intercept=False, alpha=self.ridge_alpha)
            huber.fit(c[:, None], e)
            self.alpha_ = float(huber.coef_[0])
            if self.max_alpha is not None:
                self.alpha_ = float(np.clip(self.alpha_, -self.max_alpha, self.max_alpha))
            self.intercept_ = 0.0
            
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
            
        return self

    def predict(self, c_test):
        """Predict residual correction."""
        c = np.asarray(c_test, dtype=np.float64)
        return self.intercept_ + self.alpha_ * c
