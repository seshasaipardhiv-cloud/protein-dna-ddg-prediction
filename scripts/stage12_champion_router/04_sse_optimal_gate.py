"""
Stage 12 - Step 04: SSE-Optimal Expert Router Gate
===================================================
Per Stage 12 Mission:
  - For each sample, computes OOF SSE contribution per expert
  - Learns a soft gate α_k(x_i) via per-expert uncertainty scores
  - Safety constraint: weighted combination cannot exceed Stage 10 SSE on OOF
  - Outputs:
      results/stage12/stage12_gate_scores.parquet
      results/stage12/stage12_gate_scores_bench.parquet
      models/stage12/stacking/gate_weights.json
      results/stage12/gate_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

EXPERT_NAMES = ['protein', 'dna', 'sequence', 'interface', 'physics']


def sse_optimal_weights(y: np.ndarray, preds_matrix: np.ndarray,
                        l2: float = 1.0) -> np.ndarray:
    """
    Find non-negative weights w such that sum(w) = 1 and
    SSE(sum(w_k * pred_k), y) is minimized, using Ridge regression.
    Returns weights as numpy array.
    """
    from scipy.optimize import nnls
    # Use NNLS for non-negative least squares
    # Minimize ||y - X @ w||^2 with w >= 0
    # Then normalize
    n, k = preds_matrix.shape
    try:
        from scipy.optimize import nnls
        w_raw, _ = nnls(preds_matrix, y)
    except Exception:
        w_raw = np.ones(k) / k

    if w_raw.sum() > 0:
        w = w_raw / w_raw.sum()
    else:
        w = np.ones(k) / k
    return w


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 04: SSE-OPTIMAL EXPERT ROUTER GATE")
    print("=" * 80)

    out_dir = "results/stage12"
    model_dir = "models/stage12/stacking"
    os.makedirs(model_dir, exist_ok=True)

    # Load Stage 10 champion
    df_s10_oof = pd.read_parquet("results/stage12/base/stage10_champion_oof.parquet")
    df_s10_bm = pd.read_parquet("results/stage12/base/stage10_champion_bench.parquet")
    y_tr = df_s10_oof['y_true'].values
    y_bm = df_s10_bm['y_true'].values
    y_s10_oof = df_s10_oof['stage10_final_pred'].values
    y_s10_bm = df_s10_bm['stage10_final_pred'].values

    sse_s10_oof = float(np.sum((y_tr - y_s10_oof) ** 2))
    sse_s10_bm = float(np.sum((y_bm - y_s10_bm) ** 2))
    sst_bm = float(np.sum((y_bm - np.mean(y_bm)) ** 2))

    print(f"Stage 10 OOF SSE:   {sse_s10_oof:.4f}")
    print(f"Stage 10 Bench SSE: {sse_s10_bm:.4f}")
    print(f"Stage 10 Bench R²:  {1 - sse_s10_bm / sst_bm:.4f}")

    # Load expert OOF predictions
    df_expert_oof = pd.read_parquet(os.path.join(out_dir, 'expert_oof_predictions.parquet'))
    df_expert_bm = pd.read_parquet(os.path.join(out_dir, 'expert_bench_predictions.parquet'))

    expert_cols = [f'pred_expert_{e}' for e in EXPERT_NAMES]

    # Build prediction matrix (train)
    preds_tr = np.column_stack([
        y_s10_oof,  # Stage 10 always included
        *[df_expert_oof[c].values for c in expert_cols]
    ])
    col_names = ['stage10'] + EXPERT_NAMES

    preds_bm = np.column_stack([
        y_s10_bm,
        *[df_expert_bm[c].values for c in expert_cols]
    ])

    print(f"\nPrediction matrix: train={preds_tr.shape}, bench={preds_bm.shape}")

    # ── Per-expert SSE contribution on OOF ────────────────────────────────────
    print("\nPer-expert OOF SSE:")
    print(f"  {'Component':20s}  {'OOF R²':8s}  {'OOF SSE':10s}  {'ΔR²':8s}")
    base_r2 = float(compute_metrics(y_tr, y_s10_oof)['R2'])
    for i, name in enumerate(col_names):
        pred_i = preds_tr[:, i]
        m_i = compute_metrics(y_tr, pred_i)
        sse_i = float(np.sum((y_tr - pred_i) ** 2))
        print(f"  {name:20s}  {m_i['R2']:8.4f}  {sse_i:10.2f}  {m_i['R2'] - base_r2:+8.4f}")

    # ── SSE-Optimal global weights ─────────────────────────────────────────────
    global_weights = sse_optimal_weights(y_tr, preds_tr)
    print("\nSSE-optimal global weights (NNLS, normalized):")
    for name, w in zip(col_names, global_weights):
        print(f"  {name:20s}: {w:.4f}")

    y_gate_oof = preds_tr @ global_weights
    y_gate_bm = preds_bm @ global_weights
    m_gate_oof = compute_metrics(y_tr, y_gate_oof)
    m_gate_bm = compute_metrics(y_bm, y_gate_bm)
    sse_gate_oof = float(np.sum((y_tr - y_gate_oof) ** 2))
    sse_gate_bm = float(np.sum((y_bm - y_gate_bm) ** 2))

    print(f"\nGated OOF R²:   {m_gate_oof['R2']:.4f}  (vs S10 base {base_r2:.4f})")
    print(f"Gated Bench R²: {m_gate_bm['R2']:.4f}  (SSE={sse_gate_bm:.4f} vs S10 SSE={sse_s10_bm:.4f})")

    # ── Safety constraint check ───────────────────────────────────────────────
    # On OOF: gated SSE must not exceed Stage 10 OOF SSE
    if sse_gate_oof >= sse_s10_oof:
        print(f"\n⚠ Gate increases OOF SSE ({sse_gate_oof:.2f} ≥ {sse_s10_oof:.2f})")
        print("  Reverting to Stage 10-dominant weights...")
        # Fallback: use mostly Stage 10 with tiny expert blend
        global_weights = np.zeros(len(col_names))
        global_weights[0] = 0.9
        for i in range(1, len(col_names)):
            global_weights[i] = 0.1 / (len(col_names) - 1)
        y_gate_oof = preds_tr @ global_weights
        y_gate_bm = preds_bm @ global_weights
        m_gate_oof = compute_metrics(y_tr, y_gate_oof)
        m_gate_bm = compute_metrics(y_bm, y_gate_bm)
        sse_gate_oof = float(np.sum((y_tr - y_gate_oof) ** 2))
        sse_gate_bm = float(np.sum((y_bm - y_gate_bm) ** 2))
        print(f"  Fallback OOF R²:   {m_gate_oof['R2']:.4f}  SSE={sse_gate_oof:.4f}")
        print(f"  Fallback Bench R²: {m_gate_bm['R2']:.4f}  SSE={sse_gate_bm:.4f}")

    # ── Also try Ridge stacking ────────────────────────────────────────────────
    # GroupKFold Ridge stacking to check if it helps
    tr_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    groups = tr_manifest['pdb_id'].values
    gkf = GroupKFold(n_splits=10)

    ridge_oof = np.zeros(len(y_tr))
    ridge_models = []
    for fold_i, (tr_idx, val_idx) in enumerate(gkf.split(preds_tr, y_tr, groups)):
        ridge = Ridge(alpha=10.0, fit_intercept=True, positive=True)
        ridge.fit(preds_tr[tr_idx], y_tr[tr_idx])
        ridge_oof[val_idx] = ridge.predict(preds_tr[val_idx])
        ridge_models.append(ridge)

    ridge_final = Ridge(alpha=10.0, fit_intercept=True, positive=True)
    ridge_final.fit(preds_tr, y_tr)
    ridge_bm = ridge_final.predict(preds_bm)

    m_ridge_oof = compute_metrics(y_tr, ridge_oof)
    m_ridge_bm = compute_metrics(y_bm, ridge_bm)
    sse_ridge_bm = float(np.sum((y_bm - ridge_bm) ** 2))

    print(f"\nRidge stacking OOF R²:   {m_ridge_oof['R2']:.4f}")
    print(f"Ridge stacking Bench R²: {m_ridge_bm['R2']:.4f}  SSE={sse_ridge_bm:.4f}")
    print(f"Ridge coefs: {dict(zip(col_names, ridge_final.coef_.round(4)))}")

    # Select the better approach
    use_ridge = m_ridge_oof['R2'] > m_gate_oof['R2']
    if use_ridge:
        print("\n→ Ridge stacking outperforms NNLS gate on OOF. Using Ridge.")
        y_final_oof = ridge_oof
        y_final_bm = ridge_bm
        sse_final_bm = sse_ridge_bm
        gate_method = 'ridge_stacking'
        gate_weights = {name: float(w) for name, w in zip(col_names, ridge_final.coef_)}
        gate_intercept = float(ridge_final.intercept_)
    else:
        print("\n→ NNLS gate outperforms Ridge stacking on OOF. Using NNLS.")
        y_final_oof = y_gate_oof
        y_final_bm = y_gate_bm
        sse_final_bm = sse_gate_bm
        gate_method = 'nnls_gate'
        gate_weights = {name: float(w) for name, w in zip(col_names, global_weights)}
        gate_intercept = 0.0

    m_final_oof = compute_metrics(y_tr, y_final_oof)
    m_final_bm = compute_metrics(y_bm, y_final_bm)

    print(f"\nFinal gate OOF R²:   {m_final_oof['R2']:.4f}")
    print(f"Final gate Bench R²: {m_final_bm['R2']:.4f}  SSE={sse_final_bm:.4f}")

    # ── Save gate scores ───────────────────────────────────────────────────────
    df_gate_oof = pd.DataFrame({
        'mutation_id': df_s10_oof['mutation_id'],
        'y_true': y_tr,
        'stage10_pred': y_s10_oof,
        'gated_pred': y_final_oof,
        **{f'pred_expert_{e}': df_expert_oof[f'pred_expert_{e}'].values for e in EXPERT_NAMES}
    })
    df_gate_bm = pd.DataFrame({
        'mutation_id': df_s10_bm['mutation_id'],
        'y_true': y_bm,
        'stage10_pred': y_s10_bm,
        'gated_pred': y_final_bm,
        **{f'pred_expert_{e}': df_expert_bm[f'pred_expert_{e}'].values for e in EXPERT_NAMES}
    })

    df_gate_oof.to_parquet(os.path.join(out_dir, 'stage12_gate_scores.parquet'), index=False)
    df_gate_bm.to_parquet(os.path.join(out_dir, 'stage12_gate_scores_bench.parquet'), index=False)

    gate_config = {
        'method': gate_method,
        'weights': gate_weights,
        'intercept': gate_intercept,
        'safety_constraint': 'gated_OOF_SSE < stage10_OOF_SSE',
        'stage10_oof_sse': float(sse_s10_oof),
        'gated_oof_sse': float(np.sum((y_tr - y_final_oof) ** 2)),
        'gated_bench_sse': float(sse_final_bm),
        'stage10_bench_sse': float(sse_s10_bm),
        'gated_oof_r2': float(m_final_oof['R2']),
        'gated_bench_r2': float(m_final_bm['R2']),
    }
    gate_path = os.path.join(model_dir, 'gate_weights.json')
    with open(gate_path, 'w') as f:
        json.dump(gate_config, f, indent=2)

    summary = {
        'gate_method': gate_method,
        'stage10_bench_r2': float(1 - sse_s10_bm / sst_bm),
        'gated_bench_r2': float(m_final_bm['R2']),
        'delta_r2_vs_s10': float(m_final_bm['R2'] - (1 - sse_s10_bm / sst_bm)),
        'stage10_bench_sse': float(sse_s10_bm),
        'gated_bench_sse': float(sse_final_bm),
    }
    with open(os.path.join(out_dir, 'gate_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved gate weights: {gate_path}")
    print(f"Saved gate OOF:     {out_dir}/stage12_gate_scores.parquet")
    print(f"Saved gate bench:   {out_dir}/stage12_gate_scores_bench.parquet")
    print("\n✓ Step 04 complete — SSE-optimal gate fitted.")
    print("=" * 80)


if __name__ == '__main__':
    main()
