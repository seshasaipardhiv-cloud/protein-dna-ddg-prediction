#!/usr/bin/env python3
"""
STAGE 109 - STEP 1: LEAK-CORRECTED CASCADE EVALUATION ON DEV
Author: Antigravity AI
Date: October 2026

Mission:
1. Re-run Stages 71-76 (all layers consuming STAGE70_EXPERT_PREDICTIONS_OOF and y_stage66)
   using the Stage70 saved 'fold' column as the ONLY split, in place of GroupKFold, at every layer.
2. Confirm in the log that no validation complex appears in the training set of its own layer.
3. Run Stage 98 operator fitting on top of leak-corrected Stage 76.
4. Compare original Stage 76 vs leak-corrected Stage 76 (and Stage 98):
   - Relative error (SSE/SST_dev)
   - MSE
   - Within-complex Spearman (complexes >= 4 mutations)
   - Between/within-complex split of SSE reduction
   - Complex-level bootstrap 95% CIs
   - Paired difference: Original - Corrected
5. Save results to results/stage109/STAGE109_LEAK_CORRECTED_CASCADE.csv
   and results/stage109/STAGE109_STEP1_SUMMARY.json.
6. Restore original files in results/stage71..76 from backup.
"""

import os
import sys
import json
import shutil
import runpy
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import sklearn.model_selection

def compute_within_complex_spearman(df, pred_col, min_muts=4):
    corrs = []
    for c, grp in df.groupby("complex_id"):
        if len(grp) >= min_muts:
            yt = grp["y_true"].values
            yp = grp[pred_col].values
            if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
                r, _ = spearmanr(yt, yp)
                if not np.isnan(r):
                    corrs.append(r)
    return float(np.mean(corrs)) if corrs else 0.0

def compute_sse_decomposition(y_true, y_pred, y_base, complexes):
    """
    Decomposes SSE and Delta SSE into orthogonal between-complex and within-complex parts.
    SSE = SSE_between + SSE_within
    """
    unique_c = np.unique(complexes)
    sse_b_between = 0.0
    sse_b_within = 0.0
    sse_p_between = 0.0
    sse_p_within = 0.0
    
    for c in unique_c:
        idx = np.where(complexes == c)[0]
        yt = y_true[idx]
        yb = y_base[idx]
        yp = y_pred[idx]
        
        y_mean_c = np.mean(yt)
        yb_mean_c = np.mean(yb)
        yp_mean_c = np.mean(yp)
        
        # between-complex
        sse_b_between += len(idx) * ((y_mean_c - yb_mean_c) ** 2)
        sse_p_between += len(idx) * ((y_mean_c - yp_mean_c) ** 2)
        
        # within-complex
        sse_b_within += np.sum(((yt - y_mean_c) - (yb - yb_mean_c)) ** 2)
        sse_p_within += np.sum(((yt - y_mean_c) - (yp - yp_mean_c)) ** 2)
        
    return {
        "sse_total": float(np.sum((y_true - y_pred)**2)),
        "sse_between": float(sse_p_between),
        "sse_within": float(sse_p_within),
        "delta_sse_total": float(np.sum((y_true - y_pred)**2) - np.sum((y_true - y_base)**2)),
        "delta_sse_between": float(sse_p_between - sse_b_between),
        "delta_sse_within": float(sse_p_within - sse_b_within)
    }

def bootstrap_complex_ci(df, pred_cols, base_col="y_stage66", n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = np.unique(df["complex_id"].values)
    n_c = len(unique_c)
    c_indices = {c: np.where(df["complex_id"].values == c)[0] for c in unique_c}
    
    results = {p: {"rel_err": [], "mse": [], "spearman": [], "d_sse_tot": [], "d_sse_bet": [], "d_sse_wit": []} for p in pred_cols}
    # For paired differences: orig vs corr
    paired_diffs = {
        "s76_diff": {"rel_err": [], "mse": [], "spearman": []},
        "s98_diff": {"rel_err": [], "mse": [], "spearman": []}
    }
    
    y_true_all = df["y_true"].values
    
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        df_boot = df.iloc[idx].reset_index(drop=True)
        
        yt = df_boot["y_true"].values
        yb = df_boot[base_col].values
        sst_boot = np.sum((yt - np.mean(yt))**2)
        
        boot_metrics = {}
        for p in pred_cols:
            yp = df_boot[p].values
            sse = np.sum((yt - yp)**2)
            rel_err = sse / sst_boot
            mse = np.mean((yt - yp)**2)
            sp = compute_within_complex_spearman(df_boot, p, min_muts=4)
            decomp = compute_sse_decomposition(yt, yp, yb, df_boot["complex_id"].values)
            
            results[p]["rel_err"].append(rel_err)
            results[p]["mse"].append(mse)
            results[p]["spearman"].append(sp)
            results[p]["d_sse_tot"].append(decomp["delta_sse_total"])
            results[p]["d_sse_bet"].append(decomp["delta_sse_between"])
            results[p]["d_sse_wit"].append(decomp["delta_sse_within"])
            boot_metrics[p] = {"rel_err": rel_err, "mse": mse, "spearman": sp}
            
        # Paired: original - corrected
        if "s76_orig" in pred_cols and "s76_corr" in pred_cols:
            paired_diffs["s76_diff"]["rel_err"].append(boot_metrics["s76_orig"]["rel_err"] - boot_metrics["s76_corr"]["rel_err"])
            paired_diffs["s76_diff"]["mse"].append(boot_metrics["s76_orig"]["mse"] - boot_metrics["s76_corr"]["mse"])
            paired_diffs["s76_diff"]["spearman"].append(boot_metrics["s76_orig"]["spearman"] - boot_metrics["s76_corr"]["spearman"])
            
        if "s98_orig" in pred_cols and "s98_corr" in pred_cols:
            paired_diffs["s98_diff"]["rel_err"].append(boot_metrics["s98_orig"]["rel_err"] - boot_metrics["s98_corr"]["rel_err"])
            paired_diffs["s98_diff"]["mse"].append(boot_metrics["s98_orig"]["mse"] - boot_metrics["s98_corr"]["mse"])
            paired_diffs["s98_diff"]["spearman"].append(boot_metrics["s98_orig"]["spearman"] - boot_metrics["s98_corr"]["spearman"])
            
    summary = {}
    for p in pred_cols:
        summary[p] = {}
        for m in ["rel_err", "mse", "spearman", "d_sse_tot", "d_sse_bet", "d_sse_wit"]:
            arr = results[p][m]
            summary[p][m] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5))
            }
            
    summary_paired = {}
    for k, d in paired_diffs.items():
        summary_paired[k] = {}
        for m in ["rel_err", "mse", "spearman"]:
            arr = d[m]
            if arr:
                summary_paired[k][m] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr)),
                    "ci_low": float(np.percentile(arr, 2.5)),
                    "ci_high": float(np.percentile(arr, 97.5))
                }
                
    return summary, summary_paired

def main():
    print("=" * 80)
    print("STAGE 109 - STEP 1: LEAK-CORRECTED CASCADE AUDIT AND RE-RUN")
    print("=" * 80)
    
    os.makedirs("results/stage109", exist_ok=True)
    
    # 1. Load Dev Aligned Data
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    saved_folds = df_dev["fold"].values
    complexes = df_dev["complex_id"].values
    unique_folds = sorted(np.unique(saved_folds))
    
    print(f"Loaded Development Cohort: N = {len(df_dev)} mutations, {len(np.unique(complexes))} complexes.")
    print("Saved fold partition counts:")
    for f in unique_folds:
        c_in_f = np.unique(complexes[saved_folds == f])
        print(f"  Fold {f}: N = {(saved_folds == f).sum()} mutations, {len(c_in_f)} complexes.")
        
    # Verify zero complex leakage across saved folds
    for f in unique_folds:
        val_c = set(complexes[saved_folds == f])
        tr_c = set(complexes[saved_folds != f])
        overlap = val_c.intersection(tr_c)
        assert len(overlap) == 0, f"Complex leakage in fold {f}!"
    print("VERIFIED: Zero complex leakage across saved folds (all intersections = empty).\n")
    
    # Load original predictions from backup
    df_s76_orig = pd.read_csv("results/stage109/original_cascade_backup/stage76/STAGE76_OOF_PREDICTIONS.csv")
    df_s98_orig = pd.read_csv("results/stage98/STAGE98_OOF_PREDICTIONS.csv")
    y_true = df_dev["y_true"].values
    y_s66 = df_dev["y_stage66"].values
    y_s76_orig = df_s76_orig["y_stage76"].values
    
    # Check if s98_orig has y_stage98
    y_s98_orig = df_s98_orig["y_stage98"].values if "y_stage98" in df_s98_orig.columns else df_s98_orig["y_pred"].values
    
    # Setup SavedFoldSplitter patch
    class SavedFoldSplitter:
        def __init__(self, n_splits=5):
            self.n_splits = n_splits
        def get_n_splits(self, X=None, y=None, groups=None):
            return self.n_splits
        def split(self, X, y=None, groups=None):
            N = len(X)
            for f in unique_folds:
                val_idx = np.where(saved_folds == f)[0]
                tr_idx = np.where(saved_folds != f)[0]
                # Log verification
                val_c = set(complexes[val_idx])
                tr_c = set(complexes[tr_idx])
                assert len(val_c.intersection(tr_c)) == 0, f"Complex leakage in fold {f}!"
                yield tr_idx, val_idx
                
    sklearn.model_selection.GroupKFold = SavedFoldSplitter
    print("Injected SavedFoldSplitter into sklearn.model_selection.GroupKFold.")
    
    # Run Stage 71
    print("\n--- Running Stage 71 with Saved Fold Split ---")
    scripts_s71 = [
        "scripts/stage71_teacher_oracle_breakthrough/04_axis_a_residual_distillation.py",
        "scripts/stage71_teacher_oracle_breakthrough/05_axis_b_oracle_advantage_distillation.py",
        "scripts/stage71_teacher_oracle_breakthrough/06_axis_c_low_rank_correction_geometry.py",
        "scripts/stage71_teacher_oracle_breakthrough/07_axis_d_domain_invariant_correction.py",
        "scripts/stage71_teacher_oracle_breakthrough/09_axis_f_conservative_gating.py",
        "scripts/stage71_teacher_oracle_breakthrough/11_multi_system_combination.py"
    ]
    for s in scripts_s71:
        runpy.run_path(s, run_name="__main__")
        
    # Run Stage 72
    print("\n--- Running Stage 72 with Saved Fold Split ---")
    scripts_s72 = [
        "scripts/stage72_tail_operator_breakthrough/03_tail_event_discovery.py",
        "scripts/stage72_tail_operator_breakthrough/04_tail_sign_model.py",
        "scripts/stage72_tail_operator_breakthrough/05_tail_magnitude_model.py",
        "scripts/stage72_tail_operator_breakthrough/06_mutation_operator.py",
        "scripts/stage72_tail_operator_breakthrough/07_operator_environment_tensor.py",
        "scripts/stage72_tail_operator_breakthrough/08_hierarchical_residual_field.py",
        "scripts/stage72_tail_operator_breakthrough/10_expert_low_rank_field.py",
        "scripts/stage72_tail_operator_breakthrough/11_oracle_advantage_distillation.py",
        "scripts/stage72_tail_operator_breakthrough/12_adaptive_regime_gate.py"
    ]
    for s in scripts_s72:
        runpy.run_path(s, run_name="__main__")
        
    # Run Stage 73
    print("\n--- Running Stage 73 with Saved Fold Split ---")
    scripts_s73 = [
        "scripts/stage73_extreme_event_energy_field/03_conditional_tail_distribution.py",
        "scripts/stage73_extreme_event_energy_field/04_multi_quantile_residual_field.py",
        "scripts/stage73_extreme_event_energy_field/05_extreme_value_model.py",
        "scripts/stage73_extreme_event_energy_field/06_energy_field_interactions.py",
        "scripts/stage73_extreme_event_energy_field/07_mutation_operator_manifold.py",
        "scripts/stage73_extreme_event_energy_field/08_expert_copula_latent_field.py",
        "scripts/stage73_extreme_event_energy_field/09_conformal_selective_transport.py",
        "scripts/stage73_extreme_event_energy_field/10_latent_regime_discovery.py",
        "scripts/stage73_extreme_event_energy_field/11_tail_recovery_analysis.py",
        "scripts/stage73_extreme_event_energy_field/12_assemble_stage73_oof.py"
    ]
    for s in scripts_s73:
        runpy.run_path(s, run_name="__main__")
        
    # Run Stage 75
    print("\n--- Running Stage 75 with Saved Fold Split ---")
    scripts_s75 = [
        "scripts/stage75_mechanism_conditional_residual_field/03_mechanism_features.py",
        "scripts/stage75_mechanism_conditional_residual_field/04_latent_mechanism_discovery.py",
        "scripts/stage75_mechanism_conditional_residual_field/05_mechanism_conditional_models.py",
        "scripts/stage75_mechanism_conditional_residual_field/06_tail_specialist_bank.py",
        "scripts/stage75_mechanism_conditional_residual_field/07_counterfactual_state_delta.py",
        "scripts/stage75_mechanism_conditional_residual_field/08_interaction_energy_field.py",
        "scripts/stage75_mechanism_conditional_residual_field/09_expert_latent_signal.py",
        "scripts/stage75_mechanism_conditional_residual_field/10_ood_model.py",
        "scripts/stage75_mechanism_conditional_residual_field/11_confidence_model.py",
        "scripts/stage75_mechanism_conditional_residual_field/12_residual_mixture.py"
    ]
    for s in scripts_s75:
        runpy.run_path(s, run_name="__main__")
        
    # Run Stage 76
    print("\n--- Running Stage 76 with Saved Fold Split ---")
    scripts_s76 = [
        "scripts/stage76_counterfactual_mechanism_graph/07_extreme_tail_transport.py",
        "scripts/stage76_counterfactual_mechanism_graph/08_counterfactual_mechanism.py",
        "scripts/stage76_counterfactual_mechanism_graph/09_meta_uncertainty.py",
        "scripts/stage76_counterfactual_mechanism_graph/10_ood_invariance.py",
        "scripts/stage76_counterfactual_mechanism_graph/11_residual_boost.py",
        "scripts/stage76_counterfactual_mechanism_graph/12_interaction_tensor.py",
        "scripts/stage76_counterfactual_mechanism_graph/13_contrastive_mechanism_embedding.py",
        "scripts/stage76_counterfactual_mechanism_graph/14_tail_weighting.py"
    ]
    for s in scripts_s76:
        runpy.run_path(s, run_name="__main__")
        
    df_s76_corr = pd.read_csv("results/stage76/STAGE76_OOF_PREDICTIONS.csv")
    y_s76_corr = df_s76_corr["y_stage76"].values
    
    # Run Stage 97 on top of leak-corrected Stage 76
    print("\n--- Running Stage 97 & 98 on Top of Corrected Stage 76 ---")
    df_m = pd.read_parquet("results/stage97/stage97_master_features.parquet")
    m_dev = (df_m["cohort"] == "DEVELOPMENT").values
    df_m.loc[m_dev, "y_stage76"] = y_s76_corr
    df_m.loc[m_dev, "residual_s76"] = y_true - y_s76_corr
    df_m.to_parquet("results/stage97/stage97_master_features.parquet", index=False)
    
    runpy.run_path("scripts/stage97/10_groupkfold_oof.py", run_name="__main__")
    runpy.run_path("scripts/stage98/09_groupkfold_oof.py", run_name="__main__")
    
    df_s98_corr = pd.read_csv("results/stage98/STAGE98_OOF_PREDICTIONS.csv")
    y_s97_corr = df_s98_corr["y_stage97"].values
    y_s98_corr = df_s98_corr["y_stage98"].values
    
    # Assemble master evaluation table
    df_eval = pd.DataFrame({
        "mutation_id": df_dev["canon_key"] if "canon_key" in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": complexes,
        "fold": saved_folds,
        "y_true": y_true,
        "y_mean_baseline": np.full(len(y_true), np.mean(y_true)),
        "y_stage66": y_s66,
        "s76_orig": y_s76_orig,
        "s76_corr": y_s76_corr,
        "s98_orig": y_s98_orig,
        "s98_corr": y_s98_corr
    })
    
    eval_csv_path = "results/stage109/STAGE109_LEAK_CORRECTED_CASCADE.csv"
    df_eval.to_csv(eval_csv_path, index=False)
    print(f"\nSaved leak-corrected cascade predictions: {eval_csv_path}")
    
    # Compute headline point metrics
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    
    models = ["y_mean_baseline", "y_stage66", "s76_orig", "s76_corr", "s98_orig", "s98_corr"]
    point_results = {}
    for m in models:
        yp = df_eval[m].values
        sse = float(np.sum((y_true - yp)**2))
        mse = float(np.mean((y_true - yp)**2))
        rel_err = sse / sst_dev
        sp = compute_within_complex_spearman(df_eval, m, min_muts=4)
        decomp = compute_sse_decomposition(y_true, yp, y_s66, complexes)
        point_results[m] = {
            "sse": sse,
            "mse": mse,
            "rel_err": rel_err,
            "within_complex_spearman": sp,
            "delta_sse_vs_s66": sse - float(np.sum((y_true - y_s66)**2)),
            "delta_sse_between": decomp["delta_sse_between"],
            "delta_sse_within": decomp["delta_sse_within"]
        }
        
    print("\n" + "=" * 90)
    print(f"{'Model':<18} | {'Dev SSE':>10} | {'Rel Err':>9} | {'MSE':>8} | {'Within-Sp':>10} | {'dSSE vs S66':>12} | {'dBetween':>10} | {'dWithin':>10}")
    print("=" * 90)
    for m in models:
        r = point_results[m]
        print(f"{m:<18} | {r['sse']:10.4f} | {r['rel_err']:9.6f} | {r['mse']:8.4f} | {r['within_complex_spearman']:10.4f} | {r['delta_sse_vs_s66']:+12.4f} | {r['delta_sse_between']:+10.4f} | {r['delta_sse_within']:+10.4f}")
    print("=" * 90)
    
    # Compute Bootstrap 95% CIs
    print("\nComputing 2,000 complex-level bootstrap resamples...")
    boot_summary, paired_summary = bootstrap_complex_ci(df_eval, pred_cols=["y_stage66", "s76_orig", "s76_corr", "s98_orig", "s98_corr"], base_col="y_stage66", n_boot=2000, seed=42)
    
    # Print comparison summary
    print("\n" + "=" * 90)
    print("BOOTSTRAP 95% CONFIDENCE INTERVALS (2,000 complex resamples):")
    print("=" * 90)
    for m in ["y_stage66", "s76_orig", "s76_corr", "s98_orig", "s98_corr"]:
        bs = boot_summary[m]
        print(f"{m:<12} RelErr:   {bs['rel_err']['mean']:.4f} [95% CI: {bs['rel_err']['ci_low']:.4f}, {bs['rel_err']['ci_high']:.4f}]")
        print(f"{'':<12} MSE:      {bs['mse']['mean']:.4f} [95% CI: {bs['mse']['ci_low']:.4f}, {bs['mse']['ci_high']:.4f}]")
        print(f"{'':<12} Within-Sp:{bs['spearman']['mean']:.4f} [95% CI: {bs['spearman']['ci_low']:.4f}, {bs['spearman']['ci_high']:.4f}]")
        print(f"{'':<12} dSSE_tot: {bs['d_sse_tot']['mean']:+.2f} [95% CI: {bs['d_sse_tot']['ci_low']:+.2f}, {bs['d_sse_tot']['ci_high']:+.2f}]")
        print(f"{'':<12} dSSE_bet: {bs['d_sse_bet']['mean']:+.2f} [95% CI: {bs['d_sse_bet']['ci_low']:+.2f}, {bs['d_sse_bet']['ci_high']:+.2f}]")
        print(f"{'':<12} dSSE_wit: {bs['d_sse_wit']['mean']:+.2f} [95% CI: {bs['d_sse_wit']['ci_low']:+.2f}, {bs['d_sse_wit']['ci_high']:+.2f}]")
        print("-" * 90)
        
    print("\nPAIRED DIFFERENCES (Original - Corrected, 95% CI):")
    for k, d in paired_summary.items():
        print(f"{k}:")
        print(f"  Delta RelErr:   {d['rel_err']['mean']:+.6f} [95% CI: {d['rel_err']['ci_low']:+.6f}, {d['rel_err']['ci_high']:+.6f}]")
        print(f"  Delta MSE:      {d['mse']['mean']:+.6f} [95% CI: {d['mse']['ci_low']:+.6f}, {d['mse']['ci_high']:+.6f}]")
        print(f"  Delta Within-Sp:{d['spearman']['mean']:+.6f} [95% CI: {d['spearman']['ci_low']:+.6f}, {d['spearman']['ci_high']:+.6f}]")
        
    # Save full Step 1 Summary JSON
    step1_out = {
        "status": "COMPLETED",
        "description": "Leak-corrected Stages 71-76 & 98 on development cohort using saved 'fold' split",
        "unverified_experts": [
            "Stage 66 champion anchor (pred_s66): inherited from Stage 64 fallback policy and Stage 60; upstream generation scripts are pruned/unverified",
            "Stage 70 upstream experts (pred_a_* to pred_d_*): generated using dynamic GroupKFold(5) with equal 236-mutation splits rather than the saved fold split"
        ],
        "is_upper_bound": True,
        "point_results": point_results,
        "bootstrap_summary": boot_summary,
        "paired_summary": paired_summary
    }
    with open("results/stage109/STAGE109_STEP1_SUMMARY.json", "w") as f:
        json.dump(step1_out, f, indent=2)
    print("\nSaved Step 1 summary to results/stage109/STAGE109_STEP1_SUMMARY.json")
    
    # 6. Restore original cascade directories from backup
    print("\nRestoring original cascade results directories from backup...")
    for s in [71, 72, 73, 75, 76]:
        src = f"results/stage109/original_cascade_backup/stage{s}"
        dst = f"results/stage{s}"
        if os.path.exists(src):
            shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"  Restored {dst}")
    print("Restoration complete. Master leak-corrected results preserved in results/stage109/.")

if __name__ == "__main__":
    main()
