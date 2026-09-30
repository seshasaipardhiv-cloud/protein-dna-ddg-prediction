"""
Stage 28 - Layer 2: Hierarchical Latent Affinity Model
======================================================
Deconvolves repeated experimental literature measurements into:
  - Latent biological affinity change: mu_i
  - Posterior uncertainty: Var(mu_i)
  - Source measurement offsets: b_source ~ Normal(0, tau_b^2)
  - Source slopes: gamma_source ~ Normal(0, tau_gamma^2)
  - Assay regime effects: a_assay ~ Normal(0, tau_a^2)
  - Robust Student-t measurement likelihood weights
Includes comparison against naive mean and median consensus baselines.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple

class HierarchicalLatentAffinityModel:
    """
    Iterative Empirical Bayes / EM hierarchical deconvolution model.
    y_ij = (1 + gamma_s)*mu_i + b_s + a_a + epsilon_ij
    with Student-t(nu) robust likelihood and partial pooling priors.
    """
    def __init__(
        self,
        use_source_slope: bool = False,
        use_assay_effect: bool = True,
        nu_student_t: float = 4.0,
        tau_b_prior: float = 0.5,
        tau_gamma_prior: float = 0.05,
        tau_a_prior: float = 0.3,
        prior_mu_var: float = 4.0,
        max_iter: int = 50,
        tol: float = 1e-4
    ):
        self.use_source_slope = use_source_slope
        self.use_assay_effect = use_assay_effect
        self.nu = nu_student_t
        self.tau_b_prior = tau_b_prior
        self.tau_gamma_prior = tau_gamma_prior
        self.tau_a_prior = tau_a_prior
        self.prior_mu_var = prior_mu_var
        self.max_iter = max_iter
        self.tol = tol

        # Fitted parameters
        self.mu_ = None            # (M,)
        self.var_mu_ = None        # (M,)
        self.b_source_ = None      # Dict[str, float]
        self.gamma_source_ = None  # Dict[str, float]
        self.a_assay_ = None       # Dict[str, float]
        self.sigma2_eps_ = 1.0
        self.is_fitted_ = False

    def fit(self, obs_df: pd.DataFrame, key_col: str = 'canonical_mutation_key',
            source_col: str = 'source', assay_col: str = 'assay', y_col: str = 'y_observed') -> 'HierarchicalLatentAffinityModel':
        """
        Fits the hierarchical measurement model on training observations.
        """
        df = obs_df.copy().reset_index(drop=True)
        unique_keys = sorted(df[key_col].unique())
        key_to_idx = {k: i for i, k in enumerate(unique_keys)}
        df['mut_idx'] = df[key_col].map(key_to_idx)

        unique_sources = sorted(df[source_col].unique())
        src_to_idx = {s: i for i, s in enumerate(unique_sources)}
        df['src_idx'] = df[source_col].map(src_to_idx)

        unique_assays = sorted(df[assay_col].unique())
        assay_to_idx = {a: i for i, a in enumerate(unique_assays)}
        df['assay_idx'] = df[assay_col].map(assay_to_idx)

        M = len(unique_keys)
        S = len(unique_sources)
        A = len(unique_assays)
        N = len(df)

        y = df[y_col].values.astype(np.float64)
        m_idx = df['mut_idx'].values
        s_idx = df['src_idx'].values
        a_idx = df['assay_idx'].values

        # Initialize parameters
        # Initial mu_i: empirical mean per mutation
        mu = np.zeros(M, dtype=np.float64)
        counts = np.bincount(m_idx, minlength=M)
        sums = np.bincount(m_idx, weights=y, minlength=M)
        mu = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)

        b_s = np.zeros(S, dtype=np.float64)
        gamma_s = np.zeros(S, dtype=np.float64)
        a_a = np.zeros(A, dtype=np.float64)
        sigma2 = max(0.01, float(np.var(y - mu[m_idx])))
        var_mu = np.ones(M, dtype=np.float64) * sigma2

        w = np.ones(N, dtype=np.float64)

        for it in range(self.max_iter):
            mu_old = mu.copy()

            # 1. Update Student-t IRLS weights
            # resid = y - ((1 + gamma_s[s_idx]) * mu[m_idx] + b_s[s_idx] + a_a[a_idx])
            scale_fac = 1.0 + (gamma_s[s_idx] if self.use_source_slope else 0.0)
            pred_y = scale_fac * mu[m_idx] + b_s[s_idx] + (a_a[a_idx] if self.use_assay_effect else 0.0)
            resids = y - pred_y

            # Robust Student-t weighting
            if self.nu < 100.0:
                scaled_res2 = (resids ** 2) / max(sigma2, 1e-4)
                w = (self.nu + 1.0) / (self.nu + scaled_res2)
            else:
                w = np.ones(N, dtype=np.float64)

            # 2. Update latent biological affinity mu_i and var_mu_i
            # y_target = (y - b_s[s_idx] - a_a[a_idx]) / scale_fac
            # effective_w = w * (scale_fac ** 2) / sigma2
            eff_y = (y - b_s[s_idx] - (a_a[a_idx] if self.use_assay_effect else 0.0)) / scale_fac
            eff_w = w * (scale_fac ** 2) / max(sigma2, 1e-4)

            prior_prec = 1.0 / self.prior_mu_var
            w_sum = np.bincount(m_idx, weights=eff_w, minlength=M)
            wy_sum = np.bincount(m_idx, weights=eff_w * eff_y, minlength=M)

            post_prec = prior_prec + w_sum
            mu = wy_sum / post_prec
            var_mu = 1.0 / post_prec

            # 3. Update source offsets b_s (Partial Pooling)
            # Residual without b_s
            res_no_b = y - scale_fac * mu[m_idx] - (a_a[a_idx] if self.use_assay_effect else 0.0)
            w_s = np.bincount(s_idx, weights=w, minlength=S)
            wy_s = np.bincount(s_idx, weights=w * res_no_b, minlength=S)

            tau_b2 = self.tau_b_prior ** 2
            prior_b_prec = 1.0 / tau_b2
            b_s = wy_s / (w_s + prior_b_prec * sigma2)

            # 4. Update source slope gamma_s if enabled (Heavy Regularization)
            if self.use_source_slope:
                res_no_gamma = y - mu[m_idx] - b_s[s_idx] - (a_a[a_idx] if self.use_assay_effect else 0.0)
                denom = np.bincount(s_idx, weights=w * (mu[m_idx] ** 2), minlength=S)
                numer = np.bincount(s_idx, weights=w * mu[m_idx] * res_no_gamma, minlength=S)
                tau_g2 = self.tau_gamma_prior ** 2
                prior_g_prec = 1.0 / tau_g2
                gamma_s = numer / (denom + prior_g_prec * sigma2)
                # Bounded slope
                gamma_s = np.clip(gamma_s, -0.3, 0.3)
            else:
                gamma_s = np.zeros(S, dtype=np.float64)

            # 5. Update assay effects a_a if enabled (Partial Pooling)
            if self.use_assay_effect:
                res_no_a = y - scale_fac * mu[m_idx] - b_s[s_idx]
                w_a = np.bincount(a_idx, weights=w, minlength=A)
                wy_a = np.bincount(a_idx, weights=w * res_no_a, minlength=A)
                tau_a2 = self.tau_a_prior ** 2
                prior_a_prec = 1.0 / tau_a2
                a_a = wy_a / (w_a + prior_a_prec * sigma2)
            else:
                a_a = np.zeros(A, dtype=np.float64)

            # 6. Update measurement noise sigma2
            pred_y = (1.0 + gamma_s[s_idx]) * mu[m_idx] + b_s[s_idx] + (a_a[a_idx] if self.use_assay_effect else 0.0)
            resids = y - pred_y
            sigma2 = max(0.01, float(np.sum(w * (resids ** 2)) / np.sum(w)))

            # Check convergence
            diff = np.max(np.abs(mu - mu_old))
            if diff < self.tol:
                break

        self.mu_ = mu
        self.var_mu_ = var_mu
        self.b_source_ = {s: float(b_s[i]) for i, s in enumerate(unique_sources)}
        self.gamma_source_ = {s: float(gamma_s[i]) for i, s in enumerate(unique_sources)}
        self.a_assay_ = {a: float(a_a[i]) for i, a in enumerate(unique_assays)}
        self.sigma2_eps_ = sigma2
        self.unique_keys_ = unique_keys
        self.key_to_idx_ = key_to_idx
        self.is_fitted_ = True

        return self

    def get_latent_targets_dataframe(self) -> pd.DataFrame:
        """Returns dataframe of inferred latent biological affinity and posterior uncertainty."""
        assert self.is_fitted_, "Model must be fitted."
        return pd.DataFrame({
            "canonical_mutation_key": self.unique_keys_,
            "mu_biological": self.mu_,
            "var_mu": self.var_mu_,
            "std_mu": np.sqrt(self.var_mu_),
            "distillation_weight": 1.0 / (self.var_mu_ + 1e-4)
        })

    def decode_observation(self, mu: float, source: str = 'UNKNOWN', assay: str = 'UNKNOWN') -> float:
        """
        Decodes latent biological affinity into expected observed literature measurement.
        Uses population-level zero prior for unseen sources/assays.
        """
        b = self.b_source_.get(source, 0.0)
        gamma = self.gamma_source_.get(source, 0.0) if self.use_source_slope else 0.0
        a = self.a_assay_.get(assay, 0.0) if self.use_assay_effect else 0.0
        return float((1.0 + gamma) * mu + b + a)

    def evaluate_replicate_recovery(self, obs_df: pd.DataFrame, key_col: str = 'canonical_mutation_key',
                                    y_col: str = 'y_observed') -> Dict[str, float]:
        """
        Evaluates how well the latent model reconstructs repeated measurements
        compared to naive mean and median consensus baselines.
        """
        df = obs_df.copy()
        rep_counts = df[key_col].value_counts()
        rep_keys = set(rep_counts[rep_counts >= 2].index)
        df_rep = df[df[key_col].isin(rep_keys)].copy()

        if len(df_rep) == 0:
            return {"hierarchical_rmse": 0.0, "naive_mean_rmse": 0.0, "naive_median_rmse": 0.0}

        y_true = df_rep[y_col].values
        
        # Naive mean
        mean_map = df_rep.groupby(key_col)[y_col].mean().to_dict()
        y_mean = df_rep[key_col].map(mean_map).values

        # Naive median
        med_map = df_rep.groupby(key_col)[y_col].median().to_dict()
        y_med = df_rep[key_col].map(med_map).values

        # Hierarchical reconstructed observation
        y_hier = []
        for _, r in df_rep.iterrows():
            k = r[key_col]
            s = r.get('source', r.get('source_id', 'UNKNOWN'))
            a = r.get('assay', r.get('experimental_method', 'UNKNOWN'))
            idx = self.key_to_idx_.get(k, None)
            mu_val = self.mu_[idx] if idx is not None else float(r[y_col])
            y_hier.append(self.decode_observation(mu_val, s, a))
        y_hier = np.array(y_hier)

        rmse_hier = float(np.sqrt(np.mean((y_true - y_hier) ** 2)))
        rmse_mean = float(np.sqrt(np.mean((y_true - y_mean) ** 2)))
        rmse_med = float(np.sqrt(np.mean((y_true - y_med) ** 2)))

        return {
            "n_repeated_obs": len(df_rep),
            "n_repeated_mutations": len(rep_keys),
            "hierarchical_reconstruction_rmse": rmse_hier,
            "naive_mean_reconstruction_rmse": rmse_mean,
            "naive_median_reconstruction_rmse": rmse_med,
            "hierarchical_vs_mean_delta_rmse": rmse_hier - rmse_mean
        }
