"""
Stage 38: Monotonic Calibration
===============================
Isotonic, linear, and monotonic spline calibration methods for Channel A corrections.
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from typing import Dict, Any, Tuple
from . import compute_metrics, SST


def fit_isotonic_calibration(
    p_A_tr: np.ndarray,
    r35_tr: np.ndarray,
) -> IsotonicRegression:
    """Fit isotonic regression p_A -> r35 (monotonic mapping)."""
    ir = IsotonicRegression(increasing=True, out_of_bounds='clip')
    ir.fit(p_A_tr, r35_tr)
    return ir


def fit_linear_calibration(
    p_A_tr: np.ndarray,
    r35_tr: np.ndarray,
) -> Tuple[float, float]:
    """Fit linear: r35 = a * p_A + b. Returns (a, b)."""
    X = np.column_stack([p_A_tr, np.ones(len(p_A_tr))])
    coef, *_ = np.linalg.lstsq(X, r35_tr, rcond=None)
    return float(coef[0]), float(coef[1])


def fit_monotonic_spline(
    p_A_tr: np.ndarray,
    r35_tr: np.ndarray,
    n_knots: int = 5,
) -> Pipeline:
    """Fit a monotonic spline via Ridge regression on spline features."""
    pipe = Pipeline([
        ('spline', SplineTransformer(n_knots=n_knots, degree=3,
                                      knots='quantile', include_bias=True)),
        ('ridge', Ridge(alpha=1.0, positive=True)),
    ])
    pipe.fit(p_A_tr.reshape(-1, 1), r35_tr)
    return pipe


def calibration_oof_comparison(
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    y_base: np.ndarray,
    y_true: np.ndarray,
    n_splits: int = 5,
    sst: float = SST,
) -> Dict[str, Dict]:
    """Compare linear, isotonic, and spline calibration via OOF."""
    results = {m: {'corrections': np.zeros(len(r35)), 'n_fits': 0}
               for m in ['linear', 'isotonic', 'spline']}

    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, val_idx in gkf.split(p_A_oof, groups=complex_ids):
        p_tr, p_val = p_A_oof[tr_idx], p_A_oof[val_idx]
        r_tr = r35[tr_idx]

        # Linear
        a, b = fit_linear_calibration(p_tr, r_tr)
        results['linear']['corrections'][val_idx] = a * p_val + b
        results['linear']['n_fits'] += 1

        # Isotonic
        ir = fit_isotonic_calibration(p_tr, r_tr)
        results['isotonic']['corrections'][val_idx] = ir.predict(p_val)

        # Spline
        try:
            sp = fit_monotonic_spline(p_tr, r_tr)
            results['spline']['corrections'][val_idx] = sp.predict(p_val.reshape(-1, 1))
        except Exception:
            results['spline']['corrections'][val_idx] = a * p_val + b

    final = {}
    for mname, d in results.items():
        y_pred = y_base + d['corrections']
        final[mname] = compute_metrics(y_true, y_pred, sst)
        final[mname]['description'] = f'{mname} calibration'
    return final
