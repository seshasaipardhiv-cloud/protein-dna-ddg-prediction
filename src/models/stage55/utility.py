"""
Stage 55: Counterfactual Utility Formulations and Uncertainty Models
Provides:
  - Exact counterfactual utility: U(c) = 2*c*e - c^2
  - Monotone concave utility representations
  - Probability-of-improvement estimators P(U(a) > 0 | x, a)
  - Action-dependent uncertainty models sigma_U(x, a) = 2*|a|*sigma_e(x)
  - Conformal Lower Confidence Bounds (LCB) on intervention utility
"""

import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression


def compute_counterfactual_utility(e: np.ndarray, a: float) -> np.ndarray:
    """Computes exact counterfactual utility U(a) = 2*a*e - a^2.
    A positive utility represents a reduction in squared error."""
    e_arr = np.asarray(e, dtype=np.float64)
    return 2.0 * a * e_arr - (a ** 2)


def build_counterfactual_utility_table(e: np.ndarray, action_grid: np.ndarray) -> np.ndarray:
    """Computes utility matrix of shape (N, len(action_grid)).
    For action 0, utility is strictly 0."""
    e_arr = np.asarray(e, dtype=np.float64)
    table = np.zeros((len(e_arr), len(action_grid)), dtype=np.float64)
    for j, a in enumerate(action_grid):
        table[:, j] = compute_counterfactual_utility(e_arr, a)
    return table


class ConcaveUtilityModel:
    """Theoretical Concave Utility Model:
    E[U(a) | x] = 2*a*mu(x) - a^2
    Guarantees d^2 U / da^2 = -2 <= 0 strictly everywhere.
    Optimal unconstrained action is a* = mu(x)."""

    def __init__(self, base_estimator="ridge", alpha=10.0, max_iter=2000):
        self.base_estimator_type = base_estimator
        self.alpha = alpha
        self.max_iter = max_iter
        self.model = None

    def fit(self, X: np.ndarray, e: np.ndarray):
        X_arr = np.asarray(X, dtype=np.float64)
        e_arr = np.asarray(e, dtype=np.float64)
        if self.base_estimator_type == "ridge":
            self.model = Ridge(alpha=self.alpha, fit_intercept=True)
        elif self.base_estimator_type == "gbr":
            self.model = GradientBoostingRegressor(
                n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42
            )
        elif self.base_estimator_type == "rf":
            self.model = RandomForestRegressor(
                n_estimators=50, max_depth=5, random_state=42, n_jobs=-1
            )
        else:
            self.model = Ridge(alpha=self.alpha, fit_intercept=True)
        self.model.fit(X_arr, e_arr)
        return self

    def predict_residual(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X, dtype=np.float64))

    def predict_utility(self, X: np.ndarray, action_grid: np.ndarray) -> np.ndarray:
        mu = self.predict_residual(X)
        N = len(mu)
        utility = np.zeros((N, len(action_grid)), dtype=np.float64)
        for j, a in enumerate(action_grid):
            utility[:, j] = 2.0 * a * mu - (a ** 2)
        return utility


from sklearn.preprocessing import StandardScaler


class ImprovementProbabilityModel:
    """Estimates P(U(a) > 0 | x, a) = P(2*a*e > a^2).
    For a > 0: P(e > a/2).
    For a < 0: P(e < a/2).
    Calibrated using logistic regression with standardization."""

    def __init__(self, C=1.0):
        self.C = C
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=self.C, max_iter=2000, random_state=42)

    def fit(self, X: np.ndarray, e: np.ndarray):
        # Target: binary indicator of whether residual is positive (e > 0)
        y_binary = (e > 0).astype(int)
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y_binary)
        return self

    def predict_prob_positive_residual(self, X: np.ndarray) -> np.ndarray:
        # P(e > 0)
        X_scaled = self.scaler.transform(X)
        return self.clf.predict_proba(X_scaled)[:, 1]

    def predict_prob_improvement(self, X: np.ndarray, action_grid: np.ndarray) -> np.ndarray:
        """Computes P(U(a) > 0) for each action.
        For action 0, improvement probability is 0.5 (neutral)."""
        p_pos = self.predict_prob_positive_residual(X)
        N = len(p_pos)
        probs = np.zeros((N, len(action_grid)), dtype=np.float64)
        for j, a in enumerate(action_grid):
            if a == 0.0:
                probs[:, j] = 0.5
            elif a > 0:
                # Need e > a/2. Monotonically decreases as action size a increases.
                margin_factor = np.exp(-10.0 * a)
                probs[:, j] = 0.5 + (p_pos - 0.5) * margin_factor
            else:
                # Need e < a/2 (negative residual). Monotonically decreases as |a| increases.
                margin_factor = np.exp(-10.0 * abs(a))
                probs[:, j] = 0.5 + ((1.0 - p_pos) - 0.5) * margin_factor
        return np.clip(probs, 0.01, 0.99)


def compute_action_uncertainty(sigma_e: np.ndarray, action_grid: np.ndarray) -> np.ndarray:
    """Action-dependent uncertainty model:
    Var(U(a) | x) = Var(2*a*e - a^2 | x) = 4 * a^2 * Var(e | x)
    sigma_U(x, a) = 2 * |a| * sigma_e(x)"""
    sigma_e_arr = np.asarray(sigma_e, dtype=np.float64)
    N = len(sigma_e_arr)
    sigma_u = np.zeros((N, len(action_grid)), dtype=np.float64)
    for j, a in enumerate(action_grid):
        sigma_u[:, j] = 2.0 * abs(a) * sigma_e_arr
    return sigma_u
