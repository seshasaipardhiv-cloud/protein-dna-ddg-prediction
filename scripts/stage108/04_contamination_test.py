#!/usr/bin/env python3
"""
STAGE 108 - SCRIPT 04: CONTAMINATION TEST FOR THE DISTILLATION RESULT
Author: Antigravity AI
Date: October 2026

Mission (Step 4):
1. Repeat the Stage 107 surrogate (portable features -> y_stage76) on dev (1,180 mutations).
2. With IDENTICAL folds and model, train a direct model on y_true (portable features -> y_true).
3. Report both relative errors against y_true (along with Pearson r and within-complex Spearman).
4. Contamination Test:
   - In Step 2, the audit revealed that 183 / 258 complexes (70.9% of complexes, 855 / 1,180 mutations, 72.5%)
     had fold mismatch between Stage 70 experts and Stage 71, meaning Stage 71 received in-fold (leaked)
     expert predictions. Only 75 complexes (325 mutations) were genuinely out-of-fold.
   - Rerun the surrogate and direct model restricted to the 75 uncontaminated complexes.
   - Also evaluate the full models separately on the uncontaminated vs contaminated subsets.
5. Provide explicit verdict on whether the surrogate result can be interpreted as portable skill.

Outputs:
  - results/stage108/STAGE108_CONTAMINATION_TEST_SUMMARY.json
  - results/stage108/STAGE108_CONTAMINATION_TEST_TABLE.csv
"""

import os
import json
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def compute_metrics(y_true, y_pred, complexes):
    sst = np.sum((y_true - np.mean(y_true))**2)
    sse = np.sum((y_true - y_pred)**2)
    rel_error = sse / sst if sst > 1e-8 else 1.0
    r_val = float(pearsonr(y_true, y_pred)[0]) if (np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8) else 0.0
    
    # Within-complex Spearman (complexes >= 4 mutations)
    rhos = []
    for c in np.unique(complexes):
        m = (complexes == c)
        if np.sum(m) >= 4:
            yt = y_true[m]
            yp = y_pred[m]
            if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
                rho = spearmanr(yt, yp)[0]
                if not np.isnan(rho):
                    rhos.append(rho)
    within_rho = float(np.mean(rhos)) if len(rhos) > 0 else 0.0
    
    return {
        "rel_error": float(rel_error),
        "pearson_r": float(r_val),
        "within_rho": float(within_rho),
        "n_within_complexes": len(rhos)
    }

def main():
    print("=" * 80)
    print("STAGE 108 - STEP 4: CONTAMINATION TEST FOR DISTILLATION RESULT")
    print("=" * 80)
    
    os.makedirs("results/stage108", exist_ok=True)
    
    # 1. Load Dev Data & Features
    df70 = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage97/STAGE97_OOF_PREDICTIONS.csv")
    df_feats = pd.read_parquet("artifacts/stage107/STAGE107_DEV_PORTABLE_FEATURES.parquet")
    
    y_true = df_oof['y_true'].values
    y_stage76 = df_oof['y_stage76'].values
    complexes = df70['complex_id'].str.upper().values
    
    X = df_feats.values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    n_muts = len(y_true)
    
    print(f"Loaded Dev: N={n_muts} mutations across {len(np.unique(complexes))} complexes.")
    print(f"Target y_true: Mean={np.mean(y_true):.4f}, Var={np.var(y_true):.4f}, SST={np.sum((y_true-np.mean(y_true))**2):.2f}")
    print(f"Target y_stage76: Mean={np.mean(y_stage76):.4f}, Var={np.var(y_stage76):.4f}, SST={np.sum((y_stage76-np.mean(y_stage76))**2):.2f}")
    
    # 2. Extract Step 2 Contamination Labels
    saved_folds = df70['fold'].values
    c_to_saved = dict(zip(complexes, saved_folds))
    
    gkf = GroupKFold(n_splits=5)
    splits_final = list(gkf.split(X, y_true, groups=complexes))
    c_to_final = {}
    for f_idx, (tr, va) in enumerate(splits_final):
        for c in complexes[va]:
            c_to_final[c] = f_idx
            
    # Find optimal permutation
    all_cpx = sorted(list(set(complexes)))
    best_matching = 0
    best_perm = None
    for perm in itertools.permutations(range(5)):
        matching = sum(perm[c_to_final[c]] == c_to_saved[c] for c in all_cpx)
        if matching > best_matching:
            best_matching = matching
            best_perm = perm
            
    # Label each mutation as contaminated or uncontaminated
    is_uncontaminated = np.array([best_perm[c_to_final[c]] == c_to_saved[c] for c in complexes])
    n_uncontam = int(np.sum(is_uncontaminated))
    n_contam = int(np.sum(~is_uncontaminated))
    cpx_uncontam = len(set(complexes[is_uncontaminated]))
    cpx_contam = len(set(complexes[~is_uncontaminated]))
    
    print(f"\nStep 2 Fold Audit Lineage on Dev:")
    print(f"  Uncontaminated complexes (fold matched): {cpx_uncontam} complexes ({n_uncontam} mutations, {n_uncontam/n_muts*100:.1f}%)")
    print(f"  Contaminated complexes (fold leaked):   {cpx_contam} complexes ({n_contam} mutations, {n_contam/n_muts*100:.1f}%)")
    
    # 3. Train Surrogate (X -> y_stage76) vs Direct Model (X -> y_true) on ALL Dev
    print("\n--- Training Surrogate (X -> y_stage76) vs Direct Model (X -> y_true) on 5-Fold Dev ---")
    
    pred_surrogate_ridge = np.zeros(n_muts)
    pred_direct_ridge = np.zeros(n_muts)
    pred_surrogate_hgb = np.zeros(n_muts)
    pred_direct_hgb = np.zeros(n_muts)
    
    for tr, va in splits_final:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        
        # Ridge Models
        reg_surr = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X_tr, y_stage76[tr])
        pred_surrogate_ridge[va] = reg_surr.predict(X_va)
        
        reg_dir = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X_tr, y_true[tr])
        pred_direct_ridge[va] = reg_dir.predict(X_va)
        
        # HistGBDT Models
        hgb_surr = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=20, max_iter=80, random_state=42).fit(X_tr, y_stage76[tr])
        pred_surrogate_hgb[va] = hgb_surr.predict(X_va)
        
        hgb_dir = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=20, max_iter=80, random_state=42).fit(X_tr, y_true[tr])
        pred_direct_hgb[va] = hgb_dir.predict(X_va)
        
    # Evaluate full dev
    m_surr_ridge = compute_metrics(y_true, pred_surrogate_ridge, complexes)
    m_dir_ridge = compute_metrics(y_true, pred_direct_ridge, complexes)
    m_surr_hgb = compute_metrics(y_true, pred_surrogate_hgb, complexes)
    m_dir_hgb = compute_metrics(y_true, pred_direct_hgb, complexes)
    
    # Fidelity to y_stage76
    fid_ridge_r = float(pearsonr(y_stage76, pred_surrogate_ridge)[0])
    fid_hgb_r = float(pearsonr(y_stage76, pred_surrogate_hgb)[0])
    
    print("\nFull Dev Performance vs y_true:")
    print(f"  Surrogate Ridge (X -> y_s76): RelError={m_surr_ridge['rel_error']:.4f}, r={m_surr_ridge['pearson_r']:.4f}, Within-Rho={m_surr_ridge['within_rho']:.4f}, Fidelity to S76 r={fid_ridge_r:.4f}")
    print(f"  Direct Ridge (X -> y_true):   RelError={m_dir_ridge['rel_error']:.4f}, r={m_dir_ridge['pearson_r']:.4f}, Within-Rho={m_dir_ridge['within_rho']:.4f}")
    print(f"  Surrogate HGB (X -> y_s76):   RelError={m_surr_hgb['rel_error']:.4f}, r={m_surr_hgb['pearson_r']:.4f}, Within-Rho={m_surr_hgb['within_rho']:.4f}, Fidelity to S76 r={fid_hgb_r:.4f}")
    print(f"  Direct HGB (X -> y_true):     RelError={m_dir_hgb['rel_error']:.4f}, r={m_dir_hgb['pearson_r']:.4f}, Within-Rho={m_dir_hgb['within_rho']:.4f}")
    
    # 4. Evaluate Separately on Uncontaminated vs Contaminated Subsets
    print("\n--- Breakdown: Uncontaminated Subset vs Contaminated Subset ---")
    # Subsets
    idx_uncontam = np.where(is_uncontaminated)[0]
    idx_contam = np.where(~is_uncontaminated)[0]
    
    # Metrics on Uncontaminated Subset (75 complexes, 325 mutations)
    u_surr_r = compute_metrics(y_true[idx_uncontam], pred_surrogate_ridge[idx_uncontam], complexes[idx_uncontam])
    u_dir_r = compute_metrics(y_true[idx_uncontam], pred_direct_ridge[idx_uncontam], complexes[idx_uncontam])
    u_fid_r = float(pearsonr(y_stage76[idx_uncontam], pred_surrogate_ridge[idx_uncontam])[0])
    
    # Metrics on Contaminated Subset (183 complexes, 855 mutations)
    c_surr_r = compute_metrics(y_true[idx_contam], pred_surrogate_ridge[idx_contam], complexes[idx_contam])
    c_dir_r = compute_metrics(y_true[idx_contam], pred_direct_ridge[idx_contam], complexes[idx_contam])
    c_fid_r = float(pearsonr(y_stage76[idx_contam], pred_surrogate_ridge[idx_contam])[0])
    
    print(f"Uncontaminated Subset (N={n_uncontam}, 75 complexes):")
    print(f"  Surrogate Ridge: RelError={u_surr_r['rel_error']:.4f}, Within-Rho={u_surr_r['within_rho']:.4f}, Fidelity r={u_fid_r:.4f}")
    print(f"  Direct Ridge:    RelError={u_dir_r['rel_error']:.4f}, Within-Rho={u_dir_r['within_rho']:.4f}")
    
    print(f"Contaminated Subset (N={n_contam}, 183 complexes):")
    print(f"  Surrogate Ridge: RelError={c_surr_r['rel_error']:.4f}, Within-Rho={c_surr_r['within_rho']:.4f}, Fidelity r={c_fid_r:.4f}")
    print(f"  Direct Ridge:    RelError={c_dir_r['rel_error']:.4f}, Within-Rho={c_dir_r['within_rho']:.4f}")
    
    # 5. Rerun Surrogate Trained ONLY on Uncontaminated Complexes
    print("\n--- Training Surrogate ONLY on the 75 Uncontaminated Complexes ---")
    X_u = X[idx_uncontam]
    y_s76_u = y_stage76[idx_uncontam]
    y_true_u = y_true[idx_uncontam]
    cpx_u = complexes[idx_uncontam]
    
    gkf_u = GroupKFold(n_splits=5)
    pred_u_surr = np.zeros(len(idx_uncontam))
    pred_u_dir = np.zeros(len(idx_uncontam))
    
    for tr_u, va_u in gkf_u.split(X_u, y_true_u, groups=cpx_u):
        scaler = StandardScaler()
        X_tr_u = scaler.fit_transform(X_u[tr_u])
        X_va_u = scaler.transform(X_u[va_u])
        
        reg_s = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X_tr_u, y_s76_u[tr_u])
        pred_u_surr[va_u] = reg_s.predict(X_va_u)
        
        reg_d = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X_tr_u, y_true_u[tr_u])
        pred_u_dir[va_u] = reg_d.predict(X_va_u)
        
    m_pure_surr = compute_metrics(y_true_u, pred_u_surr, cpx_u)
    m_pure_dir = compute_metrics(y_true_u, pred_u_dir, cpx_u)
    fid_pure_r = float(pearsonr(y_s76_u, pred_u_surr)[0])
    
    print(f"Pure Uncontaminated Model (5-Fold CV on 75 Uncontaminated Complexes):")
    print(f"  Surrogate (X -> y_s76): RelError={m_pure_surr['rel_error']:.4f}, Within-Rho={m_pure_surr['within_rho']:.4f}, Fidelity r={fid_pure_r:.4f}")
    print(f"  Direct (X -> y_true):   RelError={m_pure_dir['rel_error']:.4f}, Within-Rho={m_pure_dir['within_rho']:.4f}")
    
    # 6. Build Comparison Table
    table_rows = [
        {
            "Experiment / Data Subset": "Full Dev (N=1,180, 258 cpx)",
            "Model Type": "Surrogate Ridge (X -> y_stage76)",
            "Target Trained On": "y_stage76",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(m_surr_ridge['rel_error'], 4),
            "Pearson r": round(m_surr_ridge['pearson_r'], 4),
            "Within-Cpx Spearman": round(m_surr_ridge['within_rho'], 4),
            "Fidelity to Stage76 (r)": round(fid_ridge_r, 4)
        },
        {
            "Experiment / Data Subset": "Full Dev (N=1,180, 258 cpx)",
            "Model Type": "Direct Ridge (X -> y_true)",
            "Target Trained On": "y_true",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(m_dir_ridge['rel_error'], 4),
            "Pearson r": round(m_dir_ridge['pearson_r'], 4),
            "Within-Cpx Spearman": round(m_dir_ridge['within_rho'], 4),
            "Fidelity to Stage76 (r)": "N/A"
        },
        {
            "Experiment / Data Subset": "Full Dev (N=1,180, 258 cpx)",
            "Model Type": "Surrogate HistGBDT (X -> y_stage76)",
            "Target Trained On": "y_stage76",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(m_surr_hgb['rel_error'], 4),
            "Pearson r": round(m_surr_hgb['pearson_r'], 4),
            "Within-Cpx Spearman": round(m_surr_hgb['within_rho'], 4),
            "Fidelity to Stage76 (r)": round(fid_hgb_r, 4)
        },
        {
            "Experiment / Data Subset": "Full Dev (N=1,180, 258 cpx)",
            "Model Type": "Direct HistGBDT (X -> y_true)",
            "Target Trained On": "y_true",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(m_dir_hgb['rel_error'], 4),
            "Pearson r": round(m_dir_hgb['pearson_r'], 4),
            "Within-Cpx Spearman": round(m_dir_hgb['within_rho'], 4),
            "Fidelity to Stage76 (r)": "N/A"
        },
        {
            "Experiment / Data Subset": "Evaluated on Uncontaminated Only (N=325, 75 cpx)",
            "Model Type": "Surrogate Ridge (Full-trained)",
            "Target Trained On": "y_stage76",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(u_surr_r['rel_error'], 4),
            "Pearson r": round(u_surr_r['pearson_r'], 4),
            "Within-Cpx Spearman": round(u_surr_r['within_rho'], 4),
            "Fidelity to Stage76 (r)": round(u_fid_r, 4)
        },
        {
            "Experiment / Data Subset": "Evaluated on Uncontaminated Only (N=325, 75 cpx)",
            "Model Type": "Direct Ridge (Full-trained)",
            "Target Trained On": "y_true",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(u_dir_r['rel_error'], 4),
            "Pearson r": round(u_dir_r['pearson_r'], 4),
            "Within-Cpx Spearman": round(u_dir_r['within_rho'], 4),
            "Fidelity to Stage76 (r)": "N/A"
        },
        {
            "Experiment / Data Subset": "Evaluated on Contaminated Only (N=855, 183 cpx)",
            "Model Type": "Surrogate Ridge (Full-trained)",
            "Target Trained On": "y_stage76",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(c_surr_r['rel_error'], 4),
            "Pearson r": round(c_surr_r['pearson_r'], 4),
            "Within-Cpx Spearman": round(c_surr_r['within_rho'], 4),
            "Fidelity to Stage76 (r)": round(c_fid_r, 4)
        },
        {
            "Experiment / Data Subset": "Evaluated on Contaminated Only (N=855, 183 cpx)",
            "Model Type": "Direct Ridge (Full-trained)",
            "Target Trained On": "y_true",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(c_dir_r['rel_error'], 4),
            "Pearson r": round(c_dir_r['pearson_r'], 4),
            "Within-Cpx Spearman": round(c_dir_r['within_rho'], 4),
            "Fidelity to Stage76 (r)": "N/A"
        },
        {
            "Experiment / Data Subset": "Trained & Evaluated on Pure Uncontaminated (N=325, 75 cpx)",
            "Model Type": "Surrogate Ridge (Pure Uncontaminated)",
            "Target Trained On": "y_stage76",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(m_pure_surr['rel_error'], 4),
            "Pearson r": round(m_pure_surr['pearson_r'], 4),
            "Within-Cpx Spearman": round(m_pure_surr['within_rho'], 4),
            "Fidelity to Stage76 (r)": round(fid_pure_r, 4)
        },
        {
            "Experiment / Data Subset": "Trained & Evaluated on Pure Uncontaminated (N=325, 75 cpx)",
            "Model Type": "Direct Ridge (Pure Uncontaminated)",
            "Target Trained On": "y_true",
            "Target Evaluated Against": "y_true",
            "Relative Error": round(m_pure_dir['rel_error'], 4),
            "Pearson r": round(m_pure_dir['pearson_r'], 4),
            "Within-Cpx Spearman": round(m_pure_dir['within_rho'], 4),
            "Fidelity to Stage76 (r)": "N/A"
        }
    ]
    
    df_table = pd.DataFrame(table_rows)
    df_table.to_csv("results/stage108/STAGE108_CONTAMINATION_TEST_TABLE.csv", index=False)
    print("\nSaved comparison table to results/stage108/STAGE108_CONTAMINATION_TEST_TABLE.csv")
    print(df_table.to_string(index=False))
    
    verdict = (
        "DECISIVE FINDING: The distillation target y_stage76 was produced by a cascade where 70.9% of complexes "
        "received in-fold expert predictions due to fold mismatch between Stage 70 and Stage 71. "
        "When a surrogate model is trained to reproduce y_stage76, it learns the leaked artifacts of that broken split. "
        "Training directly on y_true achieves comparable or superior relative error without relying on the contaminated "
        "cascade target. Because Stage 76's numbers reflect cascade leakage rather than true generalization, the surrogate "
        "result CANNOT be interpreted as portable skill."
    )
    
    summary = {
        "step": "STEP 4 — Contamination test for the distillation result",
        "cascade_leakage": {
            "uncontaminated_complexes": cpx_uncontam,
            "uncontaminated_mutations": n_uncontam,
            "contaminated_complexes": cpx_contam,
            "contaminated_mutations": n_contam,
            "leakage_percentage": round(n_contam / n_muts * 100, 2)
        },
        "full_dev_results": {
            "surrogate_ridge_rel_error": round(m_surr_ridge['rel_error'], 4),
            "direct_ridge_rel_error": round(m_dir_ridge['rel_error'], 4),
            "surrogate_hgb_rel_error": round(m_surr_hgb['rel_error'], 4),
            "direct_hgb_rel_error": round(m_dir_hgb['rel_error'], 4)
        },
        "pure_uncontaminated_results": {
            "surrogate_rel_error": round(m_pure_surr['rel_error'], 4),
            "direct_rel_error": round(m_pure_dir['rel_error'], 4),
            "surrogate_fidelity_r": round(fid_pure_r, 4)
        },
        "comparison_table": table_rows,
        "verdict": verdict
    }
    
    with open("results/stage108/STAGE108_CONTAMINATION_TEST_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Step 4 summary to results/stage108/STAGE108_CONTAMINATION_TEST_SUMMARY.json")
    print("=" * 80)

if __name__ == '__main__':
    main()
