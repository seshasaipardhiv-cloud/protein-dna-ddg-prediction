"""
Stage 53 - Step 18: Source / Same-Complex vs Cross-Complex Diagnostic
Compares nearest-neighbour performance under:
  1. Same-complex restriction (cids_train == target_cid, within complexes with >= 2 mutations)
  2. Cross-complex restriction (cids_train != target_cid, production rule)
Quantifies whether the residual manifold signal is complex-specific or transferable across complexes.
Produces results/stage53/stage53_same_vs_cross_complex.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, compute_metrics


def run_same_vs_cross_complex():
    print("=" * 80)
    print("STAGE 53 - STEP 18: SAME-COMPLEX VS CROSS-COMPLEX DIAGNOSTIC")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_align = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_alignment_audit.csv")
    sig_data = np.load(STAGE53_RESULTS_DIR / "stage53_mutation_signatures.npz", allow_pickle=True)

    y_true = df_align["y_true"].values
    y_s47 = df_align["y_stage47"].values
    e_s47 = df_align["e_stage47"].values
    cids = df_align["complex_id"].values
    N = len(df_align)

    X_chem = sig_data["X_chem_tr"]
    X_geom = sig_data["X_geom_tr"]
    X_mech = sig_data["X_mech_tr"]
    X_all = np.column_stack([X_chem, X_geom, X_mech])

    # Standardize features
    mu = np.mean(X_all, axis=0)
    sigma = np.std(X_all, axis=0)
    sigma[sigma < 1e-6] = 1.0
    X_std = (X_all - mu) / sigma

    # Identify complexes with multiple mutations
    cid_counts = pd.Series(cids).value_counts()
    multi_mut_complexes = cid_counts[cid_counts >= 2].index.values
    multi_mut_mask = np.isin(cids, multi_mut_complexes)
    N_multi = int(np.sum(multi_mut_mask))

    print(f"  Total mutations: {N} across {len(cid_counts)} complexes")
    print(f"  Multi-mutation subset: {N_multi} mutations across {len(multi_mut_complexes)} complexes")

    same_complex_corr = np.zeros(N)
    cross_complex_corr = np.zeros(N)

    # For each mutation, compute 1-NN or k-NN under both conditions
    for i in range(N):
        cid_i = cids[i]

        # All other mutations
        other_mask = np.ones(N, dtype=bool)
        other_mask[i] = False

        # Cross-complex candidate mask: different PDB
        cross_mask = other_mask & (cids != cid_i)
        if np.sum(cross_mask) > 0:
            dists_cross = np.linalg.norm(X_std[cross_mask] - X_std[i], axis=1)
            k_eff = min(5, len(dists_cross))
            top_k_idx = np.argsort(dists_cross)[:k_eff]
            cross_complex_corr[i] = np.median(e_s47[cross_mask][top_k_idx])

        # Same-complex candidate mask: same PDB
        same_mask = other_mask & (cids == cid_i)
        if np.sum(same_mask) > 0:
            dists_same = np.linalg.norm(X_std[same_mask] - X_std[i], axis=1)
            k_eff_s = min(3, len(dists_same))
            top_k_s_idx = np.argsort(dists_same)[:k_eff_s]
            same_complex_corr[i] = np.median(e_s47[same_mask][top_k_s_idx])

    # Evaluate on the multi-mutation subset where both are available
    y_true_sub = y_true[multi_mut_mask]
    y_s47_sub = y_s47[multi_mut_mask]
    base_sse_sub = float(np.sum((y_true_sub - y_s47_sub)**2))

    # Evaluate raw additions clipped to 0.05
    c_clip = 0.05
    pred_same = y_s47_sub + np.clip(same_complex_corr[multi_mut_mask], -c_clip, c_clip)
    pred_cross = y_s47_sub + np.clip(cross_complex_corr[multi_mut_mask], -c_clip, c_clip)

    m_same = compute_metrics(y_true_sub, pred_same)
    m_cross = compute_metrics(y_true_sub, pred_cross)

    d_sse_same = m_same["sse"] - base_sse_sub
    d_sse_cross = m_cross["sse"] - base_sse_sub

    df_diag = pd.DataFrame([{
        "subset": "multi_mutation_complexes",
        "N": N_multi,
        "n_complexes": len(multi_mut_complexes),
        "base_sse": base_sse_sub,
        "same_complex_sse": m_same["sse"],
        "same_complex_delta_sse": d_sse_same,
        "same_complex_pearson_r": m_same["pearson_r"],
        "cross_complex_sse": m_cross["sse"],
        "cross_complex_delta_sse": d_sse_cross,
        "cross_complex_pearson_r": m_cross["pearson_r"],
        "transfer_ratio": float(d_sse_cross / (d_sse_same - 1e-6))
    }])

    out_csv = STAGE53_RESULTS_DIR / "stage53_same_vs_cross_complex.csv"
    df_diag.to_csv(out_csv, index=False)

    print(f"\n  [SAVED] {out_csv}")
    print(f"  Multi-mutation comparison (N={N_multi}):")
    print(f"    Baseline Stage 47 SSE: {base_sse_sub:.4f}")
    print(f"    Same-complex delta SSE:  {d_sse_same:+8.4f} (r={m_same['pearson_r']:.4f})")
    print(f"    Cross-complex delta SSE: {d_sse_cross:+8.4f} (r={m_cross['pearson_r']:.4f})")
    print("=" * 80)


if __name__ == "__main__":
    run_same_vs_cross_complex()
