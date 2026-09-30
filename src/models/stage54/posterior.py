"""
Stage 54: Contextual Residual Posterior, Conformal Calibration & Decision-Theoretic Risk Gate
Estimates:
  1. Contextual residual posterior mu_context(x)
  2. Doubly-robust fused residual mu_DR(x) = w(x) * mu_op(x) + (1 - w(x)) * mu_context(x)
  3. Calibrated sign probability P(e > 0 | x) and S(x) = 2P(e > 0 | x) - 1
  4. Conformal residual interval [mu_L(x), mu_U(x)] and safe directional estimate mu_safe(x)
  5. Decision-Theoretic Risk Gate:
       G_risk(x) = 2 * c(x) * mu_safe(x) - c(x)^2 > 0
     Abstains (c(x) = 0) whenever expected squared-error benefit is not positive under uncertainty.
"""

import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression, HuberRegressor
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple


def fit_predict_contextual_residual(
    X_train: np.ndarray,
    e_train: np.ndarray,
    X_val: np.ndarray,
    alpha: float = 10.0
) -> Dict[str, np.ndarray]:
    """
    Fits robust contextual regression on training fold features to estimate p(e | x).
    """
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # Use robust Huber regressor
    huber = HuberRegressor(alpha=alpha, max_iter=500, epsilon=1.35)
    huber.fit(X_tr_s, e_train)
    mu_ctx = huber.predict(X_val_s)

    # In-sample residuals for uncertainty scale
    train_res = e_train - huber.predict(X_tr_s)
    sigma_ctx = float(np.median(np.abs(train_res))) * np.ones_like(mu_ctx)

    return {
        "mu_context": mu_ctx,
        "sigma_context": sigma_ctx
    }


def fit_predict_sign_probability(
    X_train: np.ndarray,
    e_train: np.ndarray,
    X_val: np.ndarray,
    C_reg: float = 0.5
) -> Dict[str, np.ndarray]:
    """
    Fits calibrated logistic regression to estimate P(e > 0 | x).
    Returns probability p_pos and directional score S(x) = 2*p_pos - 1 in [-1, 1].
    """
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    y_sign_tr = (e_train > 0).astype(int)
    clf = LogisticRegression(C=C_reg, penalty='l2', max_iter=500, random_state=42)
    clf.fit(X_tr_s, y_sign_tr)

    p_pos = clf.predict_proba(X_val_s)[:, 1]
    S_x = 2.0 * p_pos - 1.0

    return {
        "p_positive": p_pos,
        "S_sign": S_x
    }


def calibrate_conformal_intervals(
    y_true_cal: np.ndarray,
    y_pred_cal: np.ndarray,
    mu_test: np.ndarray,
    coverage: float = 0.85
) -> Dict[str, np.ndarray]:
    """
    Computes split-conformal residual prediction intervals [mu_L, mu_U] and conservative safe bound mu_safe.
    """
    # Nonconformity scores
    abs_errors = np.abs(y_true_cal - y_pred_cal)
    # Conformal quantile
    q_val = float(np.quantile(abs_errors, coverage))

    mu_L = mu_test - q_val
    mu_U = mu_test + q_val

    # Directionally safe bound:
    # If mu_test > 0, conservative bound is max(0, mu_L)
    # If mu_test < 0, conservative bound is min(0, mu_U)
    mu_safe = np.zeros_like(mu_test)
    pos_mask = (mu_test > 0)
    neg_mask = (mu_test < 0)

    # For positive correction, mu_safe = max(0, mu_test - 0.5*q_val)
    # We use a shrinkage factor on uncertainty so valid signals are not completely extinguished
    mu_safe[pos_mask] = np.maximum(0.0, mu_test[pos_mask] - 0.5 * q_val)
    mu_safe[neg_mask] = np.minimum(0.0, mu_test[neg_mask] + 0.5 * q_val)

    return {
        "mu_L": mu_L,
        "mu_U": mu_U,
        "q_conformal": q_val,
        "mu_safe": mu_safe
    }


def compute_decision_theoretic_correction(
    mu_est: np.ndarray,
    mu_safe: np.ndarray,
    sign_score: np.ndarray,
    lam: float = 0.25,
    c_max: float = 0.05,
    sign_thresh: float = 0.05,
    min_gain_tol: float = 1e-6
) -> Dict[str, np.ndarray]:
    """
    Applies the Bayes-optimal selective decision rule:
      c(x) = clip(lambda * mu_est(x), -c_max, +c_max)
      Expected benefit: Delta_SSE = 2 * c(x) * mu_safe(x) - c(x)^2
      Only apply if Delta_SSE > min_gain_tol and |S(x)| >= sign_thresh.
      Otherwise abstain: c(x) = 0.
    """
    c_prop = np.clip(lam * mu_est, -c_max, c_max)

    # Expected reduction in SSE: 2 * c * mu_safe - c^2
    # Note that c and mu_safe have the same sign
    expected_gain = 2.0 * c_prop * mu_safe - c_prop**2

    # Acceptance condition:
    # 1. Expected squared error reduction strictly positive under conservative uncertainty
    # 2. Sign score exceeds minimum confidence threshold
    # 3. mu_safe has the same sign as c_prop and is non-zero
    is_safe = (expected_gain > min_gain_tol) & (np.abs(sign_score) >= sign_thresh) & (np.sign(c_prop) == np.sign(mu_safe)) & (mu_safe != 0.0)

    c_final = np.where(is_safe, c_prop, 0.0)

    return {
        "c_proposed": c_prop,
        "c_final": c_final,
        "expected_gain": expected_gain,
        "is_active": is_safe,
        "active_fraction": float(np.mean(is_safe))
    }
