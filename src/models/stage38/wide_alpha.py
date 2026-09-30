"""
Stage 38: Wide-Alpha Calibration
==================================
Fits alpha for y = y_base + alpha * p_A using nested GroupKFold OOF.
Supports:
  - Fixed zero (A1)
  - Inner OOF standard (A2)
  - Wide bounded [0, bound] (A3)
  - Unconstrained OLS (A4)
  - Huber-robust (A5)
  - Shrinkage (A6)
"""

import numpy as np
from scipy.optimize import minimize_scalar, minimize
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold
from typing import Dict, Any, Optional, Tuple, List


ALPHA_BOUNDS: List[Tuple[float, float]] = [
    (0.0, 0.10),
    (0.0, 0.25),
    (0.0, 0.50),
    (0.0, 1.00),
    (0.0, 1.50),
    (0.0, 2.00),
]


def ols_alpha(p: np.ndarray, r: np.ndarray) -> float:
    """Unconstrained OLS: alpha* = Σ(r·p) / Σ(p²)."""
    denom = float(np.sum(p ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(r * p) / denom)


def bounded_alpha(p: np.ndarray, r: np.ndarray,
                  lo: float = 0.0, hi: float = 2.0) -> float:
    """Constrained OLS alpha via scalar minimization."""
    def obj(a):
        return float(np.sum((r - a * p) ** 2))
    res = minimize_scalar(obj, bounds=(lo, hi), method='bounded')
    return float(np.clip(res.x, lo, hi))


def huber_alpha(p: np.ndarray, r: np.ndarray,
                epsilon: float = 1.35) -> float:
    """Huber-robust alpha estimation."""
    try:
        hub = HuberRegressor(fit_intercept=False, epsilon=epsilon, max_iter=300)
        hub.fit(p.reshape(-1, 1), r)
        return float(hub.coef_[0])
    except Exception:
        return ols_alpha(p, r)


def shrinkage_alpha(alpha_raw: float, shrinkage_lambda: float) -> float:
    """Apply multiplicative shrinkage: alpha_eff = alpha * (1 - lambda)."""
    return alpha_raw * (1.0 - shrinkage_lambda)


def nested_alpha_cv(
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    bound: Tuple[float, float] = (0.0, 2.0),
    n_outer: int = 5,
    n_inner: int = 5,
    seeds: List[int] = None,
    method: str = 'bounded',
) -> Dict[str, Any]:
    """
    Nested GroupKFold cross-validation to estimate alpha.

    Outer loop: evaluates generalization.
    Inner loop: selects alpha from training data only.

    Returns fold-level and seed-level alpha estimates.
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    all_alphas = []
    fold_results = []
    outer_gkf = GroupKFold(n_splits=n_outer)

    for seed in seeds:
        rng = np.random.RandomState(seed)
        for outer_fold, (outer_tr_idx, outer_val_idx) in enumerate(
                outer_gkf.split(p_A_oof, groups=complex_ids)):
            p_tr = p_A_oof[outer_tr_idx]
            r_tr = r35[outer_tr_idx]
            p_val = p_A_oof[outer_val_idx]
            r_val = r35[outer_val_idx]
            cid_tr = complex_ids[outer_tr_idx]

            # Inner OOF to select alpha
            inner_gkf = GroupKFold(n_splits=min(n_inner, len(np.unique(cid_tr))))
            best_alpha = None
            best_sse = np.inf

            # Candidate alphas for bounded search
            candidates = np.linspace(bound[0], bound[1], 50)
            inner_sses = np.zeros(len(candidates))

            for ia, a_cand in enumerate(candidates):
                sse_sum = 0.0
                for (i_tr, i_val) in inner_gkf.split(p_tr, groups=cid_tr):
                    p_ii = p_tr[i_tr]
                    r_ii = r_tr[i_tr]
                    p_iv = p_tr[i_val]
                    r_iv = r_tr[i_val]
                    # Center on training mean
                    mu = np.mean(p_ii)
                    p_ic = p_iv - mu  # use training mean to center val
                    pred = r_iv - a_cand * p_ic
                    sse_sum += float(np.sum(pred ** 2))
                inner_sses[ia] = sse_sum

            best_ia = int(np.argmin(inner_sses))
            best_alpha = float(candidates[best_ia])

            # Also compute unconstrained OLS on full outer training set
            mu_tr = np.mean(p_tr)
            p_tr_c = p_tr - mu_tr
            alpha_ols = ols_alpha(p_tr_c, r_tr)

            # Evaluate on outer validation
            p_val_c = p_val - mu_tr
            pred_val_bounded = r_val - best_alpha * p_val_c
            pred_val_ols = r_val - alpha_ols * p_val_c
            sse_bounded = float(np.sum(pred_val_bounded ** 2))
            sse_ols = float(np.sum(pred_val_ols ** 2))
            sse_zero = float(np.sum(r_val ** 2))

            all_alphas.append(best_alpha)
            fold_results.append({
                'seed': seed,
                'outer_fold': outer_fold,
                'alpha_bounded': best_alpha,
                'alpha_ols': alpha_ols,
                'bound_lo': bound[0],
                'bound_hi': bound[1],
                'val_sse_zero': sse_zero,
                'val_sse_bounded': sse_bounded,
                'val_sse_ols': sse_ols,
                'n_val': len(outer_val_idx),
            })

    alphas = np.array(all_alphas)
    return {
        'fold_results': fold_results,
        'alpha_mean': float(np.mean(alphas)),
        'alpha_std': float(np.std(alphas)),
        'alpha_median': float(np.median(alphas)),
        'alpha_min': float(np.min(alphas)),
        'alpha_max': float(np.max(alphas)),
        'bound': list(bound),
        'n_folds': n_outer,
        'n_seeds': len(seeds),
        'method': method,
    }


def all_bounds_comparison(
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    seeds: List[int] = None,
) -> List[Dict[str, Any]]:
    """Run nested CV for all six alpha bound configurations."""
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]
    results = []
    for lo, hi in ALPHA_BOUNDS:
        res = nested_alpha_cv(p_A_oof, r35, complex_ids,
                               bound=(lo, hi), seeds=seeds)
        results.append({'bound': (lo, hi), **res})
    # Also unconstrained
    ols_alphas = []
    gkf = GroupKFold(n_splits=5)
    for seed in seeds:
        for tr_idx, val_idx in gkf.split(p_A_oof, groups=complex_ids):
            mu = np.mean(p_A_oof[tr_idx])
            a_ols = ols_alpha(p_A_oof[tr_idx] - mu, r35[tr_idx])
            ols_alphas.append(a_ols)
    ols_alphas = np.array(ols_alphas)
    results.append({
        'bound': (-np.inf, np.inf),
        'alpha_mean': float(np.mean(ols_alphas)),
        'alpha_std': float(np.std(ols_alphas)),
        'alpha_median': float(np.median(ols_alphas)),
        'alpha_min': float(np.min(ols_alphas)),
        'alpha_max': float(np.max(ols_alphas)),
        'method': 'unconstrained_ols',
    })
    return results


def select_production_alpha(
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    seeds: List[int] = None,
) -> Dict[str, Any]:
    """
    Select production alpha using nested GroupKFold with wide bound [0, 2].
    Returns the median alpha across folds/seeds (stable estimate).
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]
    result = nested_alpha_cv(p_A_oof, r35, complex_ids,
                              bound=(0.0, 2.0), seeds=seeds)
    # Use median for robustness
    production_alpha = result['alpha_median']
    return {
        'production_alpha': production_alpha,
        'selection_method': 'inner_OOF_nested_GroupKFold_median',
        'bound_used': [0.0, 2.0],
        **result,
    }
