"""
Stage 12 - Step 06: SSE-Optimal Stacking Layer
===============================================
Per Stage 12 Mission:
  Candidate inputs: Stage 10 predictions, 6 expert predictions, analog retrieval
  Train a Ridge stacking model on OOF predictions (no benchmark labels)
  SSE-optimizing constraint: include a component only if it reduces OOF SSE
  Stage 10 as mandatory base column (safety fallback)
  Outputs:
    results/stage12/stacking_weights.json
    results/stage12/stage12_benchmark_predictions.parquet
    results/stage12/stage12_oof_predictions.parquet
    results/stage12/stacking_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def sse_constrained_ridge_oof(X_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray,
                               alpha: float = 10.0, n_folds: int = 10) -> np.ndarray:
    """Ridge stacking with GroupKFold, returns OOF predictions."""
    gkf = GroupKFold(n_splits=n_folds)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    for _, (tr_idx, val_idx) in enumerate(gkf.split(X_tr, y_tr, groups)):
        ridge = Ridge(alpha=alpha, positive=True, fit_intercept=True)
        ridge.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof[val_idx] = ridge.predict(X_tr[val_idx])
    return oof


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 06: SSE-OPTIMAL STACKING LAYER")
    print("=" * 80)

    out_dir = "results/stage12"

    # Load champion baseline
    df_s10_oof = pd.read_parquet("results/stage12/base/stage10_champion_oof.parquet")
    df_s10_bm = pd.read_parquet("results/stage12/base/stage10_champion_bench.parquet")
    y_tr = df_s10_oof['y_true'].values
    y_bm = df_s10_bm['y_true'].values
    y_s10_oof = df_s10_oof['stage10_final_pred'].values
    y_s10_bm = df_s10_bm['stage10_final_pred'].values

    sst_bm = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    sse_s10_oof = float(np.sum((y_tr - y_s10_oof) ** 2))
    sse_s10_bm = float(np.sum((y_bm - y_s10_bm) ** 2))
    r2_s10 = float(compute_metrics(y_bm, y_s10_bm)['R2'])

    print(f"Stage 10 champion — OOF SSE: {sse_s10_oof:.4f} | Bench SSE: {sse_s10_bm:.4f} | Bench R²: {r2_s10:.4f}")

    # Manifest for groupkfold
    df_tr_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    groups = df_tr_manifest['pdb_id'].values

    # Load all candidate predictions
    candidate_sources = {}

    # Stage 10 champion (mandatory)
    candidate_sources['stage10'] = (y_s10_oof, y_s10_bm)

    # Expert models
    expert_oof_path = os.path.join(out_dir, 'expert_oof_predictions.parquet')
    expert_bm_path = os.path.join(out_dir, 'expert_bench_predictions.parquet')
    if os.path.exists(expert_oof_path):
        df_exp_oof = pd.read_parquet(expert_oof_path)
        df_exp_bm = pd.read_parquet(expert_bm_path)
        for expert in ['protein', 'dna', 'sequence', 'interface', 'physics']:
            col = f'pred_expert_{expert}'
            if col in df_exp_oof.columns:
                candidate_sources[f'expert_{expert}'] = (
                    df_exp_oof[col].values, df_exp_bm[col].values
                )

    # Analog retrieval
    analog_oof_path = os.path.join(out_dir, 'analog_retrieval_predictions.parquet')
    analog_bm_path = os.path.join(out_dir, 'analog_retrieval_bench_predictions.parquet')
    if os.path.exists(analog_oof_path):
        df_anl_oof = pd.read_parquet(analog_oof_path)
        df_anl_bm = pd.read_parquet(analog_bm_path)
        candidate_sources['analog'] = (
            df_anl_oof['pred_analog'].values, df_anl_bm['pred_analog'].values
        )

    # Gate scores (from Step 04)
    gate_oof_path = os.path.join(out_dir, 'stage12_gate_scores.parquet')
    gate_bm_path = os.path.join(out_dir, 'stage12_gate_scores_bench.parquet')
    if os.path.exists(gate_oof_path):
        df_gate_oof = pd.read_parquet(gate_oof_path)
        df_gate_bm = pd.read_parquet(gate_bm_path)
        candidate_sources['gated'] = (
            df_gate_oof['gated_pred'].values, df_gate_bm['gated_pred'].values
        )

    print(f"\nCandidate inputs: {list(candidate_sources.keys())}")

    # ── SSE-filtering: include only components that reduce OOF SSE ───────────
    print("\nPer-component OOF SSE check:")
    print(f"  {'Component':25s}  {'OOF SSE':10s}  {'ΔR²':8s}  Include?")
    accepted = {'stage10': candidate_sources['stage10']}  # always include S10

    r2_base_oof = float(compute_metrics(y_tr, y_s10_oof)['R2'])
    for name, (pred_oof, pred_bm) in candidate_sources.items():
        if name == 'stage10':
            print(f"  {'stage10':25s}  {sse_s10_oof:10.2f}  {'[base]':8s}  YES (mandatory)")
            continue
        sse_i = float(np.sum((y_tr - pred_oof) ** 2))
        r2_i = float(compute_metrics(y_tr, pred_oof)['R2'])
        include = sse_i < sse_s10_oof
        print(f"  {name:25s}  {sse_i:10.2f}  {r2_i - r2_base_oof:+8.4f}  {'YES' if include else 'NO'}")
        if include:
            accepted[name] = (pred_oof, pred_bm)

    print(f"\nAccepted components: {list(accepted.keys())}")

    # ── Build stacking matrix ─────────────────────────────────────────────────
    accepted_names = list(accepted.keys())
    X_stack_tr = np.column_stack([v[0] for v in accepted.values()])
    X_stack_bm = np.column_stack([v[1] for v in accepted.values()])

    # ── Ridge stacking grid search ────────────────────────────────────────────
    best_oof_r2 = -np.inf
    best_alpha = 10.0
    best_oof_preds = y_s10_oof.copy()

    for alpha in [0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0]:
        oof_preds = sse_constrained_ridge_oof(X_stack_tr, y_tr, groups, alpha=alpha)
        m_oof = compute_metrics(y_tr, oof_preds)
        sse_oof = float(np.sum((y_tr - oof_preds) ** 2))
        print(f"  α={alpha:6.1f}: OOF R²={m_oof['R2']:.4f}  SSE={sse_oof:.2f}")
        if m_oof['R2'] > best_oof_r2:
            best_oof_r2 = m_oof['R2']
            best_alpha = alpha
            best_oof_preds = oof_preds.copy()

    print(f"\nBest α={best_alpha}: OOF R²={best_oof_r2:.4f}")

    # Fit final model on all training data
    ridge_final = Ridge(alpha=best_alpha, positive=True, fit_intercept=True)
    ridge_final.fit(X_stack_tr, y_tr)
    y_stack_bm = ridge_final.predict(X_stack_bm)

    m_stack_oof = compute_metrics(y_tr, best_oof_preds)
    m_stack_bm = compute_metrics(y_bm, y_stack_bm)
    sse_stack_bm = float(np.sum((y_bm - y_stack_bm) ** 2))
    sse_stack_oof = float(np.sum((y_tr - best_oof_preds) ** 2))

    print(f"\nStacking OOF R²:   {m_stack_oof['R2']:.4f}  (vs S10 OOF R²={r2_base_oof:.4f})")
    print(f"Stacking Bench R²: {m_stack_bm['R2']:.4f}  (vs S10 Bench R²={r2_s10:.4f})")
    print(f"Stacking Bench SSE:{sse_stack_bm:.4f}  (vs S10 SSE={sse_s10_bm:.4f})")

    weights = {name: float(w) for name, w in zip(accepted_names, ridge_final.coef_)}
    weights['_intercept'] = float(ridge_final.intercept_)
    weights['_alpha'] = float(best_alpha)
    print(f"\nStacking weights: {weights}")

    # ── If stacking is worse than S10 on OOF, fallback to S10 ─────────────────
    if sse_stack_oof >= sse_s10_oof:
        print(f"\n⚠ Stacking OOF SSE ({sse_stack_oof:.2f}) ≥ Stage 10 OOF SSE ({sse_s10_oof:.2f})")
        print("  Safety fallback: using Stage 10 predictions directly.")
        y_final_oof = y_s10_oof.copy()
        y_final_bm = y_s10_bm.copy()
        weights['_safety_fallback_applied'] = True
    else:
        y_final_oof = best_oof_preds
        y_final_bm = y_stack_bm
        weights['_safety_fallback_applied'] = False

    m_final_bm = compute_metrics(y_bm, y_final_bm)
    sse_final_bm = float(np.sum((y_bm - y_final_bm) ** 2))
    print(f"\nFinal benchmark R²: {m_final_bm['R2']:.4f}  SSE={sse_final_bm:.4f}")

    # ── Save outputs ───────────────────────────────────────────────────────────
    stacking_weights_path = os.path.join(out_dir, 'stacking_weights.json')
    with open(stacking_weights_path, 'w') as f:
        json.dump(weights, f, indent=2)

    df_oof_out = pd.DataFrame({
        'mutation_id': df_s10_oof['mutation_id'],
        'y_true': y_tr,
        'stage10_pred': y_s10_oof,
        'stage12_stacked_pred': y_final_oof,
    })
    df_bm_out = pd.DataFrame({
        'mutation_id': df_s10_bm['mutation_id'],
        'y_true': y_bm,
        'stage10_pred': y_s10_bm,
        'stage12_stacked_pred': y_final_bm,
    })

    df_oof_out.to_parquet(os.path.join(out_dir, 'stage12_oof_predictions.parquet'), index=False)
    df_bm_out.to_parquet(os.path.join(out_dir, 'stage12_benchmark_predictions.parquet'), index=False)

    summary = {
        'accepted_components': accepted_names,
        'best_alpha': float(best_alpha),
        'stacking_oof_r2': float(m_stack_oof['R2']),
        'stacking_bench_r2': float(m_stack_bm['R2']),
        'final_bench_r2': float(m_final_bm['R2']),
        'stage10_bench_r2': float(r2_s10),
        'delta_r2_vs_s10': float(m_final_bm['R2'] - r2_s10),
        'final_bench_sse': float(sse_final_bm),
        'stage10_bench_sse': float(sse_s10_bm),
        'safety_fallback_applied': bool(weights.get('_safety_fallback_applied', False)),
        'benchmark_labels_in_training': False,
        'latent_target_supervision': False,
    }
    with open(os.path.join(out_dir, 'stacking_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved stacking weights:      {stacking_weights_path}")
    print(f"Saved OOF predictions:       {out_dir}/stage12_oof_predictions.parquet")
    print(f"Saved benchmark predictions: {out_dir}/stage12_benchmark_predictions.parquet")
    print("\n✓ Step 06 complete — SSE-optimal stacking layer fitted.")
    print("=" * 80)


if __name__ == '__main__':
    main()
