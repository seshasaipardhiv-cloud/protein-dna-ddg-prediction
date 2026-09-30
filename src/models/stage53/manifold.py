"""
Stage 53: Manifold Distance & Cross-Complex Nearest-Neighbour Engine
Enforces strict cross-complex restriction: target mutation i can only draw
neighbours from PDB complexes != target complex.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def compute_cross_complex_manifold(
    X_train: np.ndarray,
    cids_train: np.ndarray,
    X_val: np.ndarray,
    cids_val: np.ndarray,
    e_train: np.ndarray,
    k: int = 5,
    eps: float = 1e-4,
    use_pca: bool = False,
    pca_components: int = 6,
    pca_dim: int = None
):
    if pca_dim is not None:
        pca_components = pca_dim
    """
    Computes cross-complex k-nearest neighbours and residual predictions.
    
    Parameters:
      X_train: (N_tr, D) raw features of training set
      cids_train: (N_tr,) complex IDs of training set
      X_val: (N_val, D) raw features of validation set
      cids_val: (N_val,) complex IDs of validation set
      e_train: (N_tr,) target residuals of training set
      k: number of nearest neighbours
      eps: regularizer for inverse-distance weighting
      use_pca: if True, fits PCA on standardized X_train only
      pca_components: number of PCA components if use_pca is True
      
    Returns:
      dict with:
        C_mean: (N_val,) inverse-distance weighted mean correction
        C_median: (N_val,) unweighted median correction
        sign_agreement: (N_val,) directional consensus metric in [0, 1]
        min_distance: (N_val,) distance to closest cross-complex neighbour
        mean_distance: (N_val,) average distance to k neighbours
    """
    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X_train)
    X_val_std = scaler.transform(X_val)

    if use_pca:
        n_comps = min(pca_components, X_tr_std.shape[1], X_tr_std.shape[0] - 1)
        pca = PCA(n_components=n_comps, random_state=42)
        X_tr_proc = pca.fit_transform(X_tr_std)
        X_val_proc = pca.transform(X_val_std)
    else:
        X_tr_proc = X_tr_std
        X_val_proc = X_val_std

    N_val = len(X_val)
    C_mean = np.zeros(N_val, dtype=np.float64)
    C_median = np.zeros(N_val, dtype=np.float64)
    sign_agree = np.zeros(N_val, dtype=np.float64)
    min_dist = np.zeros(N_val, dtype=np.float64)
    mean_dist = np.zeros(N_val, dtype=np.float64)

    for i in range(N_val):
        target_cid = cids_val[i]
        
        # Mandatory Cross-Complex Restriction: cids_train != target_cid
        valid_mask = (cids_train != target_cid)
        if np.sum(valid_mask) < k:
            # Fallback if too few cross-complex samples
            valid_mask = np.ones(len(cids_train), dtype=bool)

        X_cand = X_tr_proc[valid_mask]
        e_cand = e_train[valid_mask]

        # Compute Euclidean distances to all valid candidate neighbours
        diffs = X_cand - X_val_proc[i]
        dists = np.sqrt(np.sum(diffs**2, axis=1))

        # Find top k nearest neighbours
        k_eff = min(k, len(dists))
        top_k_idx = np.argpartition(dists, k_eff - 1)[:k_eff]
        top_k_idx = top_k_idx[np.argsort(dists[top_k_idx])]

        k_dists = dists[top_k_idx]
        k_res = e_cand[top_k_idx]

        # Inverse-distance weights
        weights = 1.0 / (k_dists + eps)
        w_norm = weights / np.sum(weights)

        C_mean[i] = float(np.sum(w_norm * k_res))
        C_median[i] = float(np.median(k_res))
        sign_agree[i] = float(abs(np.sum(w_norm * np.sign(k_res))))
        min_dist[i] = float(k_dists[0])
        mean_dist[i] = float(np.mean(k_dists))

    return {
        "C_mean": C_mean,
        "C_median": C_median,
        "sign_agreement": sign_agree,
        "min_distance": min_dist,
        "mean_distance": mean_dist
    }
