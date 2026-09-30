"""
Stage 38: Shrinkage, Monotonic Calibration, Robust Calibration, Placebo, Inference, Statistics
================================================================================================
Remaining model utilities collected in compact form.
"""

import numpy as np
from scipy.optimize import minimize_scalar, minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import t as t_dist
from typing import Dict, Any, List, Tuple, Optional
from . import compute_metrics, SST


# ─── shrinkage.py logic ──────────────────────────────────────────────────────

SHRINKAGE_LAMBDAS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]


def select_shrinkage_oof(
    alpha_raw: float,
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    n_splits: int = 5,
    seeds: List[int] = None,
) -> Dict[str, Any]:
    """Select shrinkage lambda via inner OOF."""
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    lambda_sses = {lam: [] for lam in SHRINKAGE_LAMBDAS}

    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        for tr_idx, val_idx in gkf.split(p_A_oof, groups=complex_ids):
            p_val = p_A_oof[val_idx] - np.mean(p_A_oof[tr_idx])
            r_val = r35[val_idx]
            for lam in SHRINKAGE_LAMBDAS:
                a_eff = alpha_raw * (1.0 - lam)
                pred = r_val - a_eff * p_val
                lambda_sses[lam].append(float(np.sum(pred ** 2)))

    mean_sses = {lam: float(np.mean(v)) for lam, v in lambda_sses.items()}
    best_lambda = min(mean_sses, key=mean_sses.get)
    return {
        'best_lambda': best_lambda,
        'mean_sses': mean_sses,
        'effective_alpha': alpha_raw * (1.0 - best_lambda),
        'all_lambdas': SHRINKAGE_LAMBDAS,
    }


# ─── monotonic_calibration.py logic ─────────────────────────────────────────

def fit_isotonic_calibration(
    p_A_tr: np.ndarray,
    r35_tr: np.ndarray,
) -> IsotonicRegression:
    """Fit isotonic regression p_A → r35 (monotonic mapping)."""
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
            results['spline']['corrections'][val_idx] = a * p_val + b  # fallback linear

    # Compute metrics for each
    final = {}
    for mname, d in results.items():
        y_pred = y_base + d['corrections']
        final[mname] = compute_metrics(y_true, y_pred, sst)
        final[mname]['description'] = f'{mname} calibration'
    return final


# ─── robust_calibration.py logic ────────────────────────────────────────────

def huber_calibration_oof(
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    y_base: np.ndarray,
    y_true: np.ndarray,
    n_splits: int = 5,
    sst: float = SST,
) -> Dict[str, Any]:
    """Huber-robust alpha calibration via OOF."""
    oof_corr = np.zeros(len(r35))
    fold_alphas = []

    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, val_idx in gkf.split(p_A_oof, groups=complex_ids):
        p_tr, p_val = p_A_oof[tr_idx], p_A_oof[val_idx]
        r_tr = r35[tr_idx]
        mu = np.mean(p_tr)
        p_tr_c = p_tr - mu
        p_val_c = p_val - mu

        try:
            hub = HuberRegressor(fit_intercept=False, epsilon=1.35, max_iter=500)
            hub.fit(p_tr_c.reshape(-1, 1), r_tr)
            alpha_h = float(hub.coef_[0])
        except Exception:
            from numpy.linalg import lstsq
            alpha_h = float(lstsq(p_tr_c.reshape(-1, 1), r_tr, rcond=None)[0][0])

        oof_corr[val_idx] = alpha_h * p_val_c
        fold_alphas.append(alpha_h)

    y_pred = y_base + oof_corr
    m = compute_metrics(y_true, y_pred, sst)
    m['fold_alphas'] = fold_alphas
    m['alpha_mean'] = float(np.mean(fold_alphas))
    m['alpha_std'] = float(np.std(fold_alphas))
    return m


# ─── placebo.py logic ────────────────────────────────────────────────────────

def run_all_placebos(
    y_base: np.ndarray,
    p_A: np.ndarray,
    y_true: np.ndarray,
    alpha: float,
    n_seeds: int = 10,
    sst: float = SST,
) -> Dict[str, Dict]:
    """
    Run all required placebo and negative controls.
    Returns dict of control_name → metrics.
    """
    from .rank_transform import (
        sign_shuffle, magnitude_shuffle, full_shuffle, gaussian_placebo,
        rank_transform, sign_only_correction, magnitude_only_correction,
    )

    controls = {}
    seeds = list(range(42, 42 + n_seeds))
    p_c = p_A - np.mean(p_A)

    def avg_metrics(fn_list):
        all_r2, all_sse = [], []
        for s in seeds:
            for fn in fn_list:
                p_ctrl = fn(p_c, seed=s)
                y_ctrl = y_base + alpha * p_ctrl
                m = compute_metrics(y_true, y_ctrl, sst)
                all_r2.append(m['r2'])
                all_sse.append(m['sse'])
        return {'r2': float(np.mean(all_r2)), 'sse': float(np.mean(all_sse)),
                'r2_std': float(np.std(all_r2))}

    # Shuffled controls
    controls['shuffled_p_A'] = avg_metrics([full_shuffle])
    controls['shuffled_sign'] = avg_metrics([sign_shuffle])
    controls['shuffled_magnitude'] = avg_metrics([magnitude_shuffle])
    controls['gaussian_p_A'] = avg_metrics([gaussian_placebo])

    # Deterministic controls
    p_rank = rank_transform(p_A)
    p_rank_c = (p_rank - np.mean(p_rank)) / (np.std(p_rank) + 1e-12) * np.std(p_c)
    y_rank = y_base + alpha * p_rank_c
    controls['rank_only'] = compute_metrics(y_true, y_rank, sst)

    gs = np.mean(np.abs(p_c))
    p_so = sign_only_correction(p_c, gs)
    y_so = y_base + alpha * p_so
    controls['sign_only'] = compute_metrics(y_true, y_so, sst)

    gsp = np.sign(np.mean(p_c)) if np.abs(np.mean(p_c)) > 1e-12 else 0.0
    p_mo = magnitude_only_correction(p_c, gsp)
    y_mo = y_base + alpha * p_mo
    controls['magnitude_only'] = compute_metrics(y_true, y_mo, sst)

    # Baseline
    controls['baseline'] = compute_metrics(y_true, y_base, sst)

    # Full model (reference)
    y_full = y_base + alpha * p_c
    controls['full_model'] = compute_metrics(y_true, y_full, sst)

    return controls


# ─── inference.py logic ──────────────────────────────────────────────────────

def make_final_prediction(
    y_base: np.ndarray,
    p_A: np.ndarray,
    alpha: float,
    center: bool = True,
) -> np.ndarray:
    """
    Stage38 final prediction:
        y38 = y_base + alpha * (p_A - mean(p_A))
    """
    corr = (p_A - np.mean(p_A)) if center else p_A.copy()
    return y_base + alpha * corr


# ─── statistics.py logic ─────────────────────────────────────────────────────

def paired_bootstrap(
    y_true: np.ndarray,
    y_stage36: np.ndarray,
    y_stage38: np.ndarray,
    sst: float = SST,
    n_iter: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap for ΔR² between Stage38 and Stage36."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    delta_r2s = []

    for _ in range(n_iter):
        idx = rng.choice(n, n, replace=True)
        yt = y_true[idx]
        y36 = y_stage36[idx]
        y38 = y_stage38[idx]
        sst_b = np.sum((yt - np.mean(yt)) ** 2)
        if sst_b < 1e-12:
            continue
        r2_36 = 1.0 - np.sum((yt - y36) ** 2) / sst
        r2_38 = 1.0 - np.sum((yt - y38) ** 2) / sst
        delta_r2s.append(r2_38 - r2_36)

    delta_r2s = np.array(delta_r2s)
    obs_delta = float(compute_metrics(y_true, y_stage38, sst)['r2'] -
                      compute_metrics(y_true, y_stage36, sst)['r2'])
    ci95 = [float(np.percentile(delta_r2s, 2.5)),
            float(np.percentile(delta_r2s, 97.5))]

    return {
        'observed_delta_r2': obs_delta,
        'bootstrap_ci_95': ci95,
        'improved_frac': float(np.mean(delta_r2s > 0)),
        'n_iter': n_iter,
        'bootstrap_mean': float(np.mean(delta_r2s)),
        'bootstrap_std': float(np.std(delta_r2s)),
        'ci_excludes_zero': bool(ci95[0] > 0),
    }


def paired_permutation(
    y_true: np.ndarray,
    y_stage36: np.ndarray,
    y_stage38: np.ndarray,
    sst: float = SST,
    n_iter: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired permutation test for mean squared error improvement."""
    rng = np.random.RandomState(seed)
    n = len(y_true)

    e36 = (y_true - y_stage36) ** 2
    e38 = (y_true - y_stage38) ** 2
    obs = float(np.mean(e36) - np.mean(e38))  # positive = Stage38 better

    perm_stats = []
    diff = e36 - e38
    for _ in range(n_iter):
        signs = rng.choice([-1, 1], size=n, replace=True)
        perm_stats.append(float(np.mean(signs * diff)))

    perm_stats = np.array(perm_stats)
    p_val = float(np.mean(perm_stats >= obs))

    return {
        'observed_mse_improvement': obs,
        'permutation_p_value': p_val,
        'significant': bool(p_val < 0.05),
        'n_iter': n_iter,
    }


def over_correction_analysis(
    y_base: np.ndarray,
    y_38: np.ndarray,
    r35_estimates: np.ndarray,
) -> Dict[str, Any]:
    """Quantify over-correction cases."""
    correction = y_38 - y_base
    baseline_error = np.abs(r35_estimates)
    ratio = np.where(baseline_error > 1e-6,
                     np.abs(correction) / baseline_error,
                     np.nan)
    valid = ratio[~np.isnan(ratio)]
    return {
        'median_correction_ratio': float(np.median(valid)),
        'p95_correction_ratio': float(np.percentile(valid, 95)),
        'worst_correction_ratio': float(np.max(valid)),
        'fraction_overcorrected': float(np.mean(np.abs(correction) > baseline_error)),
        'n_severe_overcorrection': int(np.sum(ratio > 2.0)),
    }
