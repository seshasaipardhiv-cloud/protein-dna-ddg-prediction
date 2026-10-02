"""
Stage 93 — Step 5: Comprehensive Out-of-Fold Evaluation
======================================================
Evaluates the winning Stage 93 Candidate (Model C — Conservative HGB on Mechanism Descriptors)
strictly under 5-Fold GroupKFold across all 1180 mutations in 258 complexes:
  - Exact Fold-by-Fold Metrics (SSE, R², RMSE, MAE, Pearson r)
  - Pooled OOF Metrics vs Stage 76 Reference
  - Complex-Level Record (Wins, Losses, Ties across 258 complexes)
  - Complex Sign Test p-value
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.model_selection import GroupKFold

def main():
    print("=" * 80)
    print("STAGE 93: STEP 5 — OFFICIAL OUT-OF-FOLD (OOF) EVALUATION")
    print("=" * 80)
    os.makedirs("results/stage93", exist_ok=True)
    
    df_oof = pd.read_csv("results/stage93/STAGE93_OOF_PREDICTIONS.csv")
    assert len(df_oof) == 1180, f"Expected 1180, got {len(df_oof)}"
    
    y_true = df_oof['y_true'].values
    y_s76 = df_oof['y_stage76'].values
    y_s93 = df_oof['Model_C_HGB'].values
    complexes = df_oof['complex_id'].values
    n_complexes = len(np.unique(complexes))
    
    sst = float(np.sum((y_true - np.mean(y_true))**2))
    sse_s76 = float(np.sum((y_true - y_s76)**2))
    sse_s93 = float(np.sum((y_true - y_s93)**2))
    dsse = sse_s93 - sse_s76
    
    r2_s76 = float(1.0 - sse_s76 / sst)
    r2_s93 = float(1.0 - sse_s93 / sst)
    dr2 = r2_s93 - r2_s76
    
    rmse_s76 = float(np.sqrt(np.mean((y_true - y_s76)**2)))
    rmse_s93 = float(np.sqrt(np.mean((y_true - y_s93)**2)))
    d_rmse = rmse_s93 - rmse_s76
    
    mae_s76 = float(np.mean(np.abs(y_true - y_s76)))
    mae_s93 = float(np.mean(np.abs(y_true - y_s93)))
    d_mae = mae_s93 - mae_s76
    
    pr_s76, _ = pearsonr(y_true, y_s76)
    pr_s93, _ = pearsonr(y_true, y_s93)
    d_pr = pr_s93 - pr_s76
    
    sr_s76, _ = spearmanr(y_true, y_s76)
    sr_s93, _ = spearmanr(y_true, y_s93)
    d_sr = sr_s93 - sr_s76
    
    print(f"Development Cohort (N = 1180 mutations, 258 complexes, SST = {sst:.4f}):\n")
    print(f"  Stage 76 Baseline: SSE = {sse_s76:7.4f} | R² = {r2_s76:+.6f} | RMSE = {rmse_s76:.4f} | MAE = {mae_s76:.4f} | r = {pr_s76:.4f}")
    print(f"  Stage 93 Candidate:SSE = {sse_s93:7.4f} | R² = {r2_s93:+.6f} | RMSE = {rmse_s93:.4f} | MAE = {mae_s93:.4f} | r = {pr_s93:.4f}")
    print(f"  Delta vs Stage 76: dSSE = {dsse:+7.4f} | dR² = {dr2:+.6f} | dRMSE = {d_rmse:+.4f} | dMAE = {d_mae:+.4f} | dr = {d_pr:+.4f}")
    
    # ── Fold by Fold Breakdown ────────────────────────────────────────────────
    print("\n" + "-" * 75)
    print("5-Fold GroupKFold (by complex_id) Performance Breakdown:")
    print("-" * 75)
    gkf = GroupKFold(n_splits=5)
    
    fold_table = []
    for fold, (tr, va) in enumerate(gkf.split(df_oof, y_true, complexes)):
        yt_v = y_true[va]
        ys76_v = y_s76[va]
        ys93_v = y_s93[va]
        
        f_sst = float(np.sum((yt_v - np.mean(yt_v))**2))
        f_sse_76 = float(np.sum((yt_v - ys76_v)**2))
        f_sse_93 = float(np.sum((yt_v - ys93_v)**2))
        f_dsse = f_sse_93 - f_sse_76
        
        f_r2_76 = float(1.0 - f_sse_76 / f_sst)
        f_r2_93 = float(1.0 - f_sse_93 / f_sst)
        f_dr2 = f_r2_93 - f_r2_76
        
        f_pr_76, _ = pearsonr(yt_v, ys76_v)
        f_pr_93, _ = pearsonr(yt_v, ys93_v)
        
        fold_table.append({
            'Fold': fold,
            'N_Val': len(va),
            'Complexes': len(np.unique(complexes[va])),
            'S76_SSE': f_sse_76,
            'S93_SSE': f_sse_93,
            'Delta_SSE': f_dsse,
            'S76_R2': f_r2_76,
            'S93_R2': f_r2_93,
            'Delta_R2': f_dr2,
            'S76_r': f_pr_76,
            'S93_r': f_pr_93
        })
        print(f"  Fold {fold} (N={len(va):3d}): S76 SSE={f_sse_76:6.2f} -> S93 SSE={f_sse_93:6.2f} (dSSE={f_dsse:+6.2f}) | S76 R²={f_r2_76:+.4f} -> S93 R²={f_r2_93:+.4f} (dR²={f_dr2:+.4f})")
        
    df_folds = pd.DataFrame(fold_table)
    
    # ── Complex-Level Wins, Losses, Ties ──────────────────────────────────────
    wins = losses = ties = 0
    complex_deltas = []
    
    for c in np.unique(complexes):
        m = (complexes == c)
        c_sse_76 = np.sum((y_true[m] - y_s76[m])**2)
        c_sse_93 = np.sum((y_true[m] - y_s93[m])**2)
        c_dsse = c_sse_93 - c_sse_76
        complex_deltas.append(c_dsse)
        
        if c_dsse < -1e-5:
            wins += 1
        elif c_dsse > 1e-5:
            losses += 1
        else:
            ties += 1
            
    net_wins = wins - losses
    # Two-sided binomial test on non-tied complexes
    binom_p = float(binomtest(wins, wins + losses, 0.5, alternative='two-sided').pvalue) if (wins + losses) > 0 else 1.0
    
    print("\n" + "-" * 75)
    print(f"258-Complex Record: {wins} Wins / {losses} Losses / {ties} Ties (Net: {net_wins:+d})")
    print(f"Complex Sign Test: Two-sided binomial p-value = {binom_p:.6f} {'(p < 0.05, Statistically Significant)' if binom_p < 0.05 else ''}")
    print("-" * 75)
    
    # Save OOF Summary
    summary = {
        'stage': 93,
        'candidate_name': 'Model_C_HGB (Mechanism-Resolved Residual Gradient Boosting)',
        'dataset': 'Development Cohort (results/stage70/stage70_aligned_dev.parquet)',
        'n_mutations': 1180,
        'n_complexes': n_complexes,
        'sst': sst,
        'metrics_stage76': {
            'sse': sse_s76, 'r2': r2_s76, 'rmse': rmse_s76, 'mae': mae_s76, 'pearson_r': pr_s76, 'spearman_rho': sr_s76
        },
        'metrics_stage93': {
            'sse': sse_s93, 'r2': r2_s93, 'rmse': rmse_s93, 'mae': mae_s93, 'pearson_r': pr_s93, 'spearman_rho': sr_s93
        },
        'deltas': {
            'delta_sse': dsse, 'delta_r2': dr2, 'delta_rmse': d_rmse, 'delta_mae': d_mae, 'delta_pearson_r': d_pr
        },
        'complex_record': {
            'wins': wins, 'losses': losses, 'ties': ties, 'net_wins': net_wins, 'sign_test_p': binom_p
        },
        'folds': fold_table
    }
    
    with open("results/stage93/STAGE93_OOF_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] Saved results/stage93/STAGE93_OOF_SUMMARY.json")
    print("=" * 80)

if __name__ == '__main__':
    main()
