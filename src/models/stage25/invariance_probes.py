"""
Stage 25 - Invariance Probes & Diagnostics
==========================================
Implements:
  - ComplexIDProbe: Predicts training PDB identity from latent embeddings.
      Evaluates whether invariant training successfully stripped complex identity.
  - ResidualProbe: Predicts Stage 21 champion residual from latent embeddings.
      Evaluates whether invariant training preserved residual-predictive information.
  - OrthogonalityMetric: Checks correlation with pairwise signal and Stage 21 residual.
  - MutationPreservationMetric: Computes cross-complex representation similarity for
      matching mutation transformations.
  - ComplexSwapSensitivity: Diagnostic measuring sensitivity of predictions to swapping
      complex-context features while holding mutation chemistry constant.
"""

import numpy as np
from sklearn.linear_model import RidgeClassifier, Ridge
from typing import Dict, Tuple, Optional


class ComplexIDProbe:
    """
    Evaluates complex ID predictability from learned representations.
    Lower accuracy indicates higher invariance to complex identity.
    """
    def __init__(self, alpha: float = 1.0):
        self.clf = RidgeClassifier(alpha=alpha, class_weight='balanced')

    def fit_evaluate(self, H: np.ndarray, complex_labels: np.ndarray) -> Dict[str, float]:
        """
        Fit probe on representations and return train accuracy.
        """
        self.clf.fit(H, complex_labels)
        preds = self.clf.predict(H)
        acc = float(np.mean(preds == complex_labels))
        chance_level = 1.0 / max(1, len(np.unique(complex_labels)))
        return {
            "probe_accuracy": acc,
            "chance_level": float(chance_level),
            "ratio_to_chance": float(acc / max(1e-5, chance_level))
        }


class ResidualProbe:
    """
    Evaluates Stage 21 residual predictability from learned representations.
    Higher R² indicates preserved residual-predictive signal.
    """
    def __init__(self, alpha: float = 1.0):
        self.reg = Ridge(alpha=alpha)

    def fit_evaluate(self, H: np.ndarray, residuals: np.ndarray) -> Dict[str, float]:
        self.reg.fit(H, residuals)
        preds = self.reg.predict(H)
        sst = np.sum((residuals - np.mean(residuals)) ** 2)
        sse = np.sum((residuals - preds) ** 2)
        r2 = float(1.0 - (sse / max(1e-6, sst)))
        corr = float(np.corrcoef(residuals, preds)[0, 1]) if np.std(preds) > 1e-6 else 0.0
        return {
            "residual_probe_r2": r2,
            "residual_probe_corr": corr,
            "residual_probe_sse": float(sse)
        }


def compute_orthogonality_metrics(
    H: np.ndarray,
    pairwise_signal: np.ndarray,
    residuals: np.ndarray
) -> Dict[str, float]:
    """
    Computes correlation between representation principal axis / components
    and the pairwise signal vs Stage 21 residual.
    """
    # First principal component of embeddings
    H_centered = H - np.mean(H, axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(H_centered, full_matrices=False)
    h_pc1 = U[:, 0]
    
    corr_pc1_pw = float(np.corrcoef(h_pc1, pairwise_signal)[0, 1])
    corr_pc1_res = float(np.corrcoef(h_pc1, residuals)[0, 1])
    
    # Mean absolute correlation across all embedding dimensions
    corrs_pw = [abs(float(np.corrcoef(H[:, j], pairwise_signal)[0, 1])) for j in range(H.shape[1])]
    corrs_res = [abs(float(np.corrcoef(H[:, j], residuals)[0, 1])) for j in range(H.shape[1])]
    
    return {
        "corr_pc1_pairwise": corr_pc1_pw,
        "corr_pc1_residual": corr_pc1_res,
        "mean_abs_corr_pairwise": float(np.mean(corrs_pw)),
        "mean_abs_corr_residual": float(np.mean(corrs_res))
    }


def compute_mutation_preservation(
    H: np.ndarray,
    mut_keys: np.ndarray,
    complexes: np.ndarray
) -> Dict[str, float]:
    """
    Measures cosine similarity between representations of the same mutation
    type occurring across different PDB complexes.
    Higher value means representation treats mutation physics consistently
    regardless of complex ID.
    """
    # Normalize H
    norms = np.linalg.norm(H, axis=1, keepdims=True)
    norms = np.where(norms < 1e-6, 1.0, norms)
    H_norm = H / norms
    
    same_mut_sims = []
    diff_mut_sims = []
    
    unique_muts, counts = np.unique(mut_keys, return_counts=True)
    mult_muts = unique_muts[counts >= 2]
    
    for m in mult_muts:
        idxs = np.where(mut_keys == m)[0]
        cpxs = complexes[idxs]
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                if cpxs[i] != cpxs[j]:
                    sim = float(np.dot(H_norm[idxs[i]], H_norm[idxs[j]]))
                    same_mut_sims.append(sim)
                    
    # Sample baseline similarity across different mutations and different complexes
    rng = np.random.RandomState(42)
    sample_a = rng.choice(len(H), size=min(1000, len(H)))
    sample_b = rng.choice(len(H), size=min(1000, len(H)))
    for a, b in zip(sample_a, sample_b):
        if a != b and complexes[a] != complexes[b] and mut_keys[a] != mut_keys[b]:
            sim = float(np.dot(H_norm[a], H_norm[b]))
            diff_mut_sims.append(sim)
            
    mean_same = float(np.mean(same_mut_sims)) if len(same_mut_sims) > 0 else 0.0
    mean_diff = float(np.mean(diff_mut_sims)) if len(diff_mut_sims) > 0 else 0.0
    
    return {
        "mean_same_mutation_cross_cpx_sim": mean_same,
        "mean_diff_mutation_cross_cpx_sim": mean_diff,
        "preservation_margin": float(mean_same - mean_diff),
        "n_evaluated_pairs": len(same_mut_sims)
    }


def compute_complex_swap_sensitivity(
    encoder_fn,
    X_original: np.ndarray,
    complexes: np.ndarray,
    context_slice: slice = slice(20, 77),
    n_swaps: int = 500,
    seed: int = 42
) -> Dict[str, float]:
    """
    Diagnostic swap test: Takes mutation transformation features (chemistry etc.),
    swaps the complex-context features (geometry, interface, novelty) with another
    complex, and measures the average change in representation / prediction.
    An invariant model should exhibit lower sensitivity to context swaps.
    """
    rng = np.random.RandomState(seed)
    N = len(X_original)
    sensitivities = []
    
    for _ in range(n_swaps):
        idx_a = rng.randint(0, N)
        # Find different complex
        diff_idxs = np.where(complexes != complexes[idx_a])[0]
        if len(diff_idxs) == 0:
            continue
        idx_b = rng.choice(diff_idxs)
        
        x_orig = X_original[idx_a:idx_a+1].copy()
        x_swap = x_orig.copy()
        x_swap[:, context_slice] = X_original[idx_b:idx_b+1, context_slice]
        
        h_orig = encoder_fn(x_orig)
        h_swap = encoder_fn(x_swap)
        
        # Relative norm difference
        diff_norm = np.linalg.norm(h_orig - h_swap) / max(1e-5, np.linalg.norm(h_orig))
        sensitivities.append(float(diff_norm))
        
    return {
        "mean_swap_sensitivity": float(np.mean(sensitivities)),
        "median_swap_sensitivity": float(np.median(sensitivities)),
        "std_swap_sensitivity": float(np.std(sensitivities))
    }
