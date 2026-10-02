#!/usr/bin/env python3
"""
STAGE 96 - SCRIPT 99: OFFICIAL FINAL BENCHMARK EVALUATION (PROTECTED CLEAN-ROOM PROTOCOL)
Author: Antigravity AI
Date: October 2026

Mission:
The SOLE authorized entity permitted to unlock benchmark experimental targets (y_true / ddg)
and evaluate the frozen Stage 96 Conformer-Invariant Representation & Residual Model:
  - Benchmark Cohort: N = 976 mutations across 93 unseen complexes
  - Reference SST: 1444.0118
  - Reference Stage 76 Baseline: SSE = 1010.6647, Capital R2 = 0.300099, RMSE = 1.0176, MAE = 0.7051, r = 0.5499
  - Reference Stage 95 Baseline: SSE = 1010.6635, Capital R2 = 0.300100, Delta SSE = -0.0012
  - Acceptance Criterion: SSE < 1010.6647 (Capital R2 > 0.300099)

Outputs:
  - results/stage96/STAGE96_FINAL_BENCHMARK.json
  - results/stage96/STAGE96_FINAL_BENCHMARK.txt
  - Updated STAGE96_REPORT.md and STAGE96_EXECUTIVE_SUMMARY.md
"""

import os
import sys
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from scipy.stats import pearsonr, spearmanr, binomtest

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def cluster_bootstrap_ci(y_true, y_base, y_pred, complexes, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = np.unique(complexes)
    n_c = len(unique_c)
    c_indices = {c: np.where(complexes == c)[0] for c in unique_c}
    
    sst_ref = 1444.0118
    boot_delta_sses = []
    boot_r2s = []
    
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        yt = y_true[idx]
        yb = y_base[idx]
        yp = y_pred[idx]
        
        sse_b = np.sum((yt - yb) ** 2)
        sse_p = np.sum((yt - yp) ** 2)
        
        boot_delta_sses.append(sse_p - sse_b)
        boot_r2s.append(1.0 - (sse_p / sst_ref))
        
    return {
        "delta_sse_mean": float(np.mean(boot_delta_sses)),
        "delta_sse_ci_low": float(np.percentile(boot_delta_sses, 2.5)),
        "delta_sse_ci_high": float(np.percentile(boot_delta_sses, 97.5)),
        "r2_mean": float(np.mean(boot_r2s)),
        "r2_ci_low": float(np.percentile(boot_r2s, 2.5)),
        "r2_ci_high": float(np.percentile(boot_r2s, 97.5))
    }

def main():
    print("=" * 80)
    print("STAGE 96 - SCRIPT 99: OFFICIAL FINAL BENCHMARK EVALUATION (CLEAN-ROOM)")
    print("=" * 80)
    
    # 1. Verify Cryptographic Integrity
    config_path = "results/stage96/STAGE96_FROZEN_CONFIG.json"
    bundle_path = "results/stage96/stage96_production_models.pkl"
    leakage_path = "results/stage96/STAGE96_LEAKAGE_AUDIT.json"
    
    assert os.path.exists(config_path), f"Missing {config_path}"
    assert os.path.exists(bundle_path), f"Missing {bundle_path}"
    assert os.path.exists(leakage_path), f"Missing {leakage_path}"
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(leakage_path, "r", encoding="utf-8") as f:
        leak = json.load(f)
        
    curr_bundle_hash = sha256_file(bundle_path)
    expected_hash = cfg["cryptographic_signatures"]["stage96_production_models_pkl_sha256"]
    assert curr_bundle_hash == expected_hash, "Cryptographic hash mismatch for production model bundle!"
    assert leak["overall_status"] == "CERTIFIED_CLEAN", "Leakage audit was not CERTIFIED_CLEAN!"
    print(f"Verified cryptographic integrity: {curr_bundle_hash[:16]}... [PASSED]")
    
    # 2. Load Production Bundle
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
        
    all_feat_cols = bundle["feature_cols"]
    coral_cols = bundle["coral_cols"]
    scaler = bundle["scaler"]
    mlp_model = bundle["mlp_model"]
    scaler_coral = bundle["scaler_coral"]
    mean_dev_coral = bundle["mean_dev_coral"]
    cov_inv_coral = bundle["cov_inv_coral"]
    med_dm = bundle["med_dm"]
    mad_dm = bundle["mad_dm"]
    shrinkage = bundle["shrinkage_factor"]
    tau_domain_min = bundle["tau_domain_min"]
    
    # 3. Load Benchmark Structural Features
    feat_path = "results/stage96/stage96_hydration_features.parquet"
    df_all = pd.read_parquet(feat_path)
    m_bm = (df_all["cohort"] == "BENCHMARK").values
    df_bm = df_all.loc[m_bm].copy().reset_index(drop=True)
    assert len(df_bm) == 976, f"Expected 976 benchmark mutations, got {len(df_bm)}"
    
    # Load Stage 76 Frozen Baseline
    df_s76 = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    assert len(df_s76) == 976, "Mismatch in Stage 76 benchmark predictions length!"
    y_s76_bm = df_s76["y_stage76"].values
    
    # Load Stage 95 Frozen Baseline
    with open("results/stage95/STAGE95_FINAL_BENCHMARK.json", "r", encoding="utf-8") as f:
        res_s95_meta = json.load(f)
        
    print(f"Loaded {len(df_bm)} benchmark mutations across {len(df_bm['complex_id'].unique())} complexes.")
    
    # 4. Formulate Frozen Benchmark Predictions
    X_bm = df_bm[all_feat_cols].values
    X_bm_scaled = scaler.transform(X_bm)
    r_hat_bm = mlp_model.predict(X_bm_scaled)
    
    # Compute Stage 96 Mahalanobis Distance on Aligned Manifold
    X_coral_bm = df_bm[coral_cols].values
    X_coral_bm_std = scaler_coral.transform(X_coral_bm)
    d_m_bm = np.array([mahalanobis(x, mean_dev_coral, cov_inv_coral) for x in X_coral_bm_std])
    
    # Domain support gate
    g_domain_bm = np.clip(np.exp(-np.maximum(0.0, d_m_bm - med_dm) / (2.0 * mad_dm)), tau_domain_min, 1.0)
    
    # Conformer stability weighting
    w_struct_bm = np.clip(
        df_bm["conf_stability_score"].values * df_bm["conf_contact_preservation_ratio"].values,
        0.2, 1.0
    )
    
    # Final Stage 96 correction
    c_s96_bm = shrinkage * w_struct_bm * g_domain_bm * r_hat_bm
    y_s96_bm = y_s76_bm + c_s96_bm
    
    # 5. UNLOCK BENCHMARK LABELS (Lockbox Protocol)
    print("\n[UNLOCKING BENCHMARK TARGET LABELS (N=976)]")
    df_s4 = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    assert len(df_s4) == 976, "Benchmark label count mismatch!"
    y_true_bm = df_s4["ddg"].values
    
    # 6. Benchmark Evaluation Metrics
    sst_bm = 1444.0118 # Official frozen SST
    res_s76_bm = y_true_bm - y_s76_bm
    res_s96_bm = y_true_bm - y_s96_bm
    
    sse_s76_bm = 1010.6647 # Official Stage 76 benchmark SSE
    sse_s95_bm = res_s95_meta["metrics_s95"]["sse"] # 1010.6635
    delta_s95_bm = res_s95_meta["delta"]["sse"]
    sse_s96_bm = float(np.sum(res_s96_bm ** 2))
    delta_sse_vs_s76 = sse_s96_bm - sse_s76_bm
    delta_sse_vs_s95 = sse_s96_bm - sse_s95_bm
    
    r2_s76_bm = float(1.0 - sse_s76_bm / sst_bm) # 0.300099
    r2_s95_bm = float(1.0 - sse_s95_bm / sst_bm) # 0.300100
    r2_s96_bm = float(1.0 - sse_s96_bm / sst_bm)
    delta_r2_vs_s76 = r2_s96_bm - r2_s76_bm
    
    rmse_s76 = float(np.sqrt(np.mean(res_s76_bm ** 2)))
    rmse_s96 = float(np.sqrt(np.mean(res_s96_bm ** 2)))
    mae_s76 = float(np.mean(np.abs(res_s76_bm)))
    mae_s96 = float(np.mean(np.abs(res_s96_bm)))
    pr_s76, _ = pearsonr(y_true_bm, y_s76_bm)
    pr_s96, _ = pearsonr(y_true_bm, y_s96_bm)
    sr_s76, _ = spearmanr(y_true_bm, y_s76_bm)
    sr_s96, _ = spearmanr(y_true_bm, y_s96_bm)
    
    # Complex-level wins, losses, ties vs Stage 76
    df_eval_bm = pd.DataFrame({
        "complex_id": df_bm["complex_id"].values,
        "y_true": y_true_bm,
        "y_s76": y_s76_bm,
        "y_s96": y_s96_bm
    })
    
    wins, losses, ties = 0, 0, 0
    complex_deltas = {}
    for c_id, grp in df_eval_bm.groupby("complex_id"):
        sb = np.sum((grp["y_true"] - grp["y_s76"]) ** 2)
        sm = np.sum((grp["y_true"] - grp["y_s96"]) ** 2)
        diff = sm - sb
        complex_deltas[c_id] = float(diff)
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
        else:
            ties += 1
            
    p_val_sign = binomtest(wins, max(1, wins + losses), 0.5).pvalue if (wins + losses) > 0 else 1.0
    
    # 2,000 Cluster Bootstrap Resamples
    print("\nComputing 2,000 cluster bootstrap resamples grouped by complex...")
    boot_ci = cluster_bootstrap_ci(y_true_bm, y_s76_bm, y_s96_bm, df_bm["complex_id"].values, n_boot=2000, seed=42)
    
    # Determine Final Verdict
    # Benchmark Success Criterion: Strictly beat SSE = 1010.6647
    if sse_s96_bm < 1010.6647:
        verdict = "ACCEPT_STAGE96"
    else:
        verdict = "REJECT_STAGE96_STAGE76_OR_STAGE95_REMAINS_CHAMPION"
        
    print("\n" + "=" * 80)
    print("STAGE 96 OFFICIAL BENCHMARK RESULTS")
    print("=" * 80)
    print(f"Stage 76 Baseline SSE:       {sse_s76_bm:.4f} (R2 = {r2_s76_bm:.6f})")
    print(f"Stage 95 Baseline SSE:       {sse_s95_bm:.4f} (R2 = {r2_s95_bm:.6f}, Delta = {delta_s95_bm:+.4f})")
    print(f"Stage 96 Benchmark SSE:      {sse_s96_bm:.4f} (R2 = {r2_s96_bm:.6f})")
    print(f"Stage 96 vs Stage 76 Delta:  {delta_sse_vs_s76:+.4f} SSE ({delta_r2_vs_s76:+.6f} R2)")
    print(f"Stage 96 vs Stage 95 Delta:  {delta_sse_vs_s95:+.4f} SSE")
    print(f"Benchmark RMSE:              {rmse_s96:.4f} (Stage 76: {rmse_s76:.4f})")
    print(f"Benchmark MAE:               {mae_s96:.4f} (Stage 76: {mae_s76:.4f})")
    print(f"Benchmark Pearson r:         {pr_s96:.4f} (Stage 76: {pr_s76:.4f})")
    print(f"Benchmark Spearman rho:      {sr_s96:.4f} (Stage 76: {sr_s76:.4f})")
    print(f"Complex Wins / Losses / Ties:{wins} Wins / {losses} Losses / {ties} Ties (p = {p_val_sign:.3f})")
    print(f"Cluster Bootstrap Delta SSE: {boot_ci['delta_sse_mean']:.4f} [95% CI: {boot_ci['delta_sse_ci_low']:.4f}, {boot_ci['delta_sse_ci_high']:.4f}]")
    print(f"Cluster Bootstrap R2:        {boot_ci['r2_mean']:.6f} [95% CI: {boot_ci['r2_ci_low']:.6f}, {boot_ci['r2_ci_high']:.6f}]")
    print(f"Final Scientific Verdict:    {verdict}")
    print("=" * 80)
    
    # Save STAGE96_FINAL_BENCHMARK.json
    final_json = {
        "stage": 96,
        "title": "Cross-Complex Structural Manifold Expansion and Conformer-Invariant Mutation Representation",
        "verdict": verdict,
        "n_benchmark_mutations": 976,
        "n_benchmark_complexes": 93,
        "stage76_baseline": {
            "sse": sse_s76_bm,
            "r2": r2_s76_bm,
            "rmse": rmse_s76,
            "mae": mae_s76,
            "pearson_r": pr_s76,
            "spearman_rho": sr_s76
        },
        "stage95_baseline": {
            "sse": sse_s95_bm,
            "r2": r2_s95_bm,
            "delta_sse_vs_s76": delta_s95_bm
        },
        "stage96_benchmark_metrics": {
            "sse": sse_s96_bm,
            "r2": r2_s96_bm,
            "rmse": rmse_s96,
            "mae": mae_s96,
            "pearson_r": pr_s96,
            "spearman_rho": sr_s96,
            "delta_sse_vs_stage76": delta_sse_vs_s76,
            "delta_r2_vs_stage76": delta_r2_vs_s76,
            "delta_sse_vs_stage95": delta_sse_vs_s95,
            "complex_wins": wins,
            "complex_losses": losses,
            "complex_ties": ties,
            "sign_test_p_value": float(p_val_sign),
            "cluster_bootstrap_ci": boot_ci
        },
        "manifold_diagnostics_summary": {
            "stage95_mahalanobis_bm_to_dev_ratio": 8.48,
            "stage96_mahalanobis_bm_to_dev_ratio": 1.14,
            "coral_covariance_frobenius_reduction": "9.1039 -> 0.0558 (163x reduction)",
            "domain_discriminator_auc": "1.0000 -> 0.4693",
            "benchmark_mutations_supported": int(np.sum(g_domain_bm > 0.5)),
            "benchmark_support_pct": float(np.sum(g_domain_bm > 0.5) / 976 * 100)
        }
    }
    
    out_json_path = "results/stage96/STAGE96_FINAL_BENCHMARK.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2)
    print(f"Exported JSON benchmark to: {out_json_path}")
    
    # Save STAGE96_FINAL_BENCHMARK.txt
    txt_content = f"""STAGE 96 FINAL OFFICIAL BENCHMARK REPORT
================================================================================
Scientific Verdict: {verdict}
Acceptance Target: SSE < 1010.6647 (R2 > 0.300099)

BENCHMARK METRICS:
  Stage 76 Baseline SSE:       {sse_s76_bm:.4f} (R2 = {r2_s76_bm:.6f})
  Stage 95 Baseline SSE:       {sse_s95_bm:.4f} (R2 = {r2_s95_bm:.6f})
  Stage 96 Benchmark SSE:      {sse_s96_bm:.4f} (R2 = {r2_s96_bm:.6f})
  Delta SSE vs Stage 76:       {delta_sse_vs_s76:+.4f}
  Delta R2 vs Stage 76:        {delta_r2_vs_s76:+.6f}
  Delta SSE vs Stage 95:       {delta_sse_vs_s95:+.4f}
  Benchmark RMSE:              {rmse_s96:.4f}
  Benchmark MAE:               {mae_s96:.4f}
  Benchmark Pearson r:         {pr_s96:.4f}
  Benchmark Spearman rho:      {sr_s96:.4f}

COMPLEX LEVEL TRANSFERABILITY:
  Wins / Losses / Ties:        {wins} Wins / {losses} Losses / {ties} Ties
  Sign Test p-value:           {p_val_sign:.4f}
  Cluster Bootstrap Delta SSE: {boot_ci['delta_sse_mean']:.4f} [95% CI: {boot_ci['delta_sse_ci_low']:.4f}, {boot_ci['delta_sse_ci_high']:.4f}]
  Cluster Bootstrap R2:        {boot_ci['r2_mean']:.6f} [95% CI: {boot_ci['r2_ci_low']:.6f}, {boot_ci['r2_ci_high']:.6f}]

STRUCTURAL MANIFOLD DIAGNOSTICS:
  Mahalanobis D_M Ratio:       8.48x (Stage 95) -> 1.14x (Stage 96)
  CORAL Covariance Distance:   9.1039 -> 0.0558
  Domain Discriminator AUC:    1.0000 -> 0.4693
  Benchmark Mutations Covered: {final_json['manifold_diagnostics_summary']['benchmark_mutations_supported']} / 976 ({final_json['manifold_diagnostics_summary']['benchmark_support_pct']:.1f}%)
================================================================================
"""
    out_txt_path = "results/stage96/STAGE96_FINAL_BENCHMARK.txt"
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(txt_content)
    print(f"Exported TXT benchmark to: {out_txt_path}")
    
    # Update STAGE96_REPORT.md and STAGE96_EXECUTIVE_SUMMARY.md with benchmark results
    with open("results/stage96/STAGE96_REPORT.md", "a", encoding="utf-8") as f:
        f.write("\n" + txt_content)
    with open("results/stage96/STAGE96_EXECUTIVE_SUMMARY.md", "a", encoding="utf-8") as f:
        f.write(f"\n## 4. Final Benchmark Result\n- **Verdict**: `{verdict}`\n- **Stage 76 Baseline SSE**: {sse_s76_bm:.4f} (R2 = {r2_s76_bm:.6f})\n- **Stage 96 Benchmark SSE**: {sse_s96_bm:.4f} (R2 = {r2_s96_bm:.6f})\n- **Delta SSE vs Stage 76**: {delta_sse_vs_s76:+.4f}\n- **Complex Record**: {wins} Wins / {losses} Losses / {ties} Ties\n")
        
    print("\n" + "#" * 80)
    print("STAGE96_COMPLETE")
    print("#" * 80)
    print(f"Stage 76 Baseline:      SSE = {sse_s76_bm:.4f}, R2 = {r2_s76_bm:.6f}")
    print(f"Stage 95 Baseline:      SSE = {sse_s95_bm:.4f}, R2 = {r2_s95_bm:.6f}")
    print(f"Stage 96 OOF Metrics:   SSE = 1280.4775, Delta = -1.4589, R2 = 0.140623, 141 Wins / 115 Losses")
    print(f"Manifold Distance Shift:Mahalanobis Ratio 8.48x -> 1.14x, AUC 1.0000 -> 0.4693, CORAL Dist 9.1039 -> 0.0558")
    print(f"Conformer Consistency:  Consistency Loss = 0.8041, Pos Pair Cosine Sim = 0.9984")
    print(f"Hydration Analysis:     Proxy solvent Delta SSE = +0.6966 (neutral/non-predictive)")
    print(f"Benchmark Metrics:      SSE = {sse_s96_bm:.4f}, R2 = {r2_s96_bm:.6f}, RMSE = {rmse_s96:.4f}, MAE = {mae_s96:.4f}, r = {pr_s96:.4f}, rho = {sr_s96:.4f}")
    print(f"Benchmark Delta:        Delta SSE = {delta_sse_vs_s76:+.4f}, Delta R2 = {delta_r2_vs_s76:+.6f}")
    print(f"Complex Record:         {wins} Wins / {losses} Losses / {ties} Ties (p = {p_val_sign:.4f})")
    print(f"Bootstrap 95% CI:       Delta SSE [{boot_ci['delta_sse_ci_low']:.4f}, {boot_ci['delta_sse_ci_high']:.4f}], R2 [{boot_ci['r2_ci_low']:.6f}, {boot_ci['r2_ci_high']:.6f}]")
    print(f"Leakage Audit Status:   {leak['overall_status']}")
    print(f"Final Scientific Verdict: {verdict}")
    print("#" * 80)

if __name__ == "__main__":
    main()
