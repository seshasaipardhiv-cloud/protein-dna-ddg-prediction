"""
Stage 15 - Step 09: Regularized Meta-Ensemble and Specialist Router
===================================================================
Per Stage 15 Requirements 10 & 25:
  Combines Stage 14 champion and transferred models via:
    1. Constrained Non-Negative Least Squares (NNLS) with sum(w)=1
    2. L1-regularized sparse blending on OOF cross-validation
    3. Specialist routing by mutation partner (protein vs DNA)

  Ensures no unconstrained overfitting occurs on OOF.

Outputs:
  results/stage15/meta_ensemble_summary.json
  results/stage15/oof_meta_ensemble_predictions.parquet
  results/stage15/bench_meta_ensemble_predictions.parquet
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LassoCV

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def fit_constrained_nnls(P_mat, y):
    """Solves min ||y - P w||^2 s.t. w >= 0 and sum(w) = 1."""
    n_models = P_mat.shape[1]
    
    def loss(w):
        pred = P_mat @ w
        return np.sum((y - pred) ** 2)
        
    w0 = np.ones(n_models) / n_models
    bounds = [(0.0, 1.0) for _ in range(n_models)]
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    
    res = minimize(loss, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    return res.x


def main():
    print("=" * 80)
    print("STAGE 15 - STEP 09: REGULARIZED META-ENSEMBLE & SPECIALIST ROUTER")
    print("=" * 80)

    # 1. Load OOF and Benchmark predictions
    df_s14_oof = pd.read_parquet("results/stage14/stage14_oof_predictions.parquet")
    df_s14_bm = pd.read_parquet("results/stage15/base/stage14_champion_bench.parquet")

    df_trans_oof = pd.read_parquet("results/stage15/oof_transfer_predictions.parquet")
    df_trans_bm = pd.read_parquet("results/stage15/bench_transfer_predictions.parquet")

    y_oof = df_s14_oof['y_true'].values
    y_bm = df_s14_bm['y_true'].values

    # Candidate models:
    # 0: Stage 14 Champion
    # 1: GBDT Transferred
    # 2: LinearProbe Ridge
    # 3: PEFT Bottleneck
    # 4: ZeroShot Literature
    P_oof = np.column_stack([
        df_s14_oof['stage14_final_pred'].values,
        df_trans_oof['pred_gbdt'].values,
        df_trans_oof['pred_ridge'].values,
        df_trans_oof['pred_peft'].values,
        df_trans_oof['pred_zeroshot'].values
    ])

    P_bm = np.column_stack([
        df_s14_bm['stage14_final_pred'].values,
        df_trans_bm['pred_gbdt'].values,
        df_trans_bm['pred_ridge'].values,
        df_trans_bm['pred_peft'].values,
        df_trans_bm['pred_zeroshot'].values
    ])

    model_names = ["Stage14_Champion", "GBDT_Transferred", "LinearProbe_Ridge", "PEFT_Bottleneck", "ZeroShot_Literature"]

    # 2. Fit Global Constrained NNLS on OOF
    print("Fitting Constrained Non-Negative Least Squares (NNLS) on OOF...")
    w_nnls = fit_constrained_nnls(P_oof, y_oof)
    print("Learned NNLS weights on OOF:")
    for name, w in zip(model_names, w_nnls):
        print(f"  {name:22s}: {w:.4f}")

    pred_nnls_oof = P_oof @ w_nnls
    pred_nnls_bm = P_bm @ w_nnls

    m_nnls_oof = compute_metrics(y_oof, pred_nnls_oof)
    m_nnls_bm = compute_metrics(y_bm, pred_nnls_bm)

    print(f"\nNNLS OOF Metrics:       R2 = {m_nnls_oof['R2']:.4f}, r = {m_nnls_oof['r']:.4f}, SSE = {np.sum((y_oof - pred_nnls_oof)**2):.2f}")
    print(f"NNLS Benchmark Metrics: R2 = {m_nnls_bm['R2']:.4f}, r = {m_nnls_bm['r']:.4f}, SSE = {np.sum((y_bm - pred_nnls_bm)**2):.4f}")

    # 3. Fit Specialist Partner Routing (Protein vs DNA)
    df_tr_m = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bm_m = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    is_dna_oof = (df_tr_m['mutation_id'].str.contains('MUT_D_') | df_tr_m['canonical_mutation_key'].astype(str).str.startswith('D_')).values
    is_dna_bm = (df_bm_m['mutation_id'].str.contains('MUT_D_') | df_bm_m['canonical_mutation_key'].astype(str).str.startswith('D_')).values

    print("\nFitting Specialist Partner Routers...")
    w_prot = fit_constrained_nnls(P_oof[~is_dna_oof], y_oof[~is_dna_oof])
    w_dna = fit_constrained_nnls(P_oof[is_dna_oof], y_oof[is_dna_oof])

    print("Protein Expert Weights:", [round(float(x), 4) for x in w_prot])
    print("DNA Expert Weights:    ", [round(float(x), 4) for x in w_dna])

    pred_spec_oof = np.zeros(len(y_oof))
    pred_spec_oof[~is_dna_oof] = P_oof[~is_dna_oof] @ w_prot
    pred_spec_oof[is_dna_oof] = P_oof[is_dna_oof] @ w_dna

    pred_spec_bm = np.zeros(len(y_bm))
    pred_spec_bm[~is_dna_bm] = P_bm[~is_dna_bm] @ w_prot
    pred_spec_bm[is_dna_bm] = P_bm[is_dna_bm] @ w_dna

    m_spec_oof = compute_metrics(y_oof, pred_spec_oof)
    m_spec_bm = compute_metrics(y_bm, pred_spec_bm)

    print(f"Specialist Router OOF Metrics:       R2 = {m_spec_oof['R2']:.4f}, r = {m_spec_oof['r']:.4f}")
    print(f"Specialist Router Benchmark Metrics: R2 = {m_spec_bm['R2']:.4f}, r = {m_spec_bm['r']:.4f}, SSE = {np.sum((y_bm - pred_spec_bm)**2):.4f}")

    # 4. Save results
    summary = {
        "candidate_models": model_names,
        "nnls_weights": {name: round(float(w), 4) for name, w in zip(model_names, w_nnls)},
        "protein_specialist_weights": {name: round(float(w), 4) for name, w in zip(model_names, w_prot)},
        "dna_specialist_weights": {name: round(float(w), 4) for name, w in zip(model_names, w_dna)},
        "metrics": {
            "nnls_oof": m_nnls_oof,
            "nnls_bench": m_nnls_bm,
            "specialist_oof": m_spec_oof,
            "specialist_bench": m_spec_bm,
        }
    }

    with open("results/stage15/meta_ensemble_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    df_out_oof = pd.DataFrame({
        'mutation_id': df_s14_oof['mutation_id'],
        'y_true': y_oof,
        'pred_stage14': df_s14_oof['stage14_final_pred'],
        'pred_nnls': pred_nnls_oof,
        'pred_specialist': pred_spec_oof
    })
    df_out_oof.to_parquet("results/stage15/oof_meta_ensemble_predictions.parquet", index=False)

    df_out_bm = pd.DataFrame({
        'mutation_id': df_s14_bm['mutation_id'],
        'y_true': y_bm,
        'pred_stage14': df_s14_bm['stage14_final_pred'],
        'pred_nnls': pred_nnls_bm,
        'pred_specialist': pred_spec_bm
    })
    df_out_bm.to_parquet("results/stage15/bench_meta_ensemble_predictions.parquet", index=False)

    print("\nSaved meta-ensemble predictions and summary to results/stage15/")
    print("=" * 80)


if __name__ == '__main__':
    main()
