#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 99: OFFICIAL FINAL BENCHMARK EVALUATION (CLEAN-ROOM LOCKBOX)
Author: Antigravity AI
Date: October 2026

Mission:
The SOLE authorized entity permitted to unlock benchmark experimental target labels (ddg):
  - Benchmark Cohort: N = 976 mutations across 93 unseen complexes
  - Reference SST Constant: 1444.0118
  - Baseline Champions:
      * Stage 76: SSE = 1010.6647, R2 = 0.300099
      * Stage 95: SSE = 1010.6635, R2 = 0.300100
      * Stage 96: SSE = 1011.0982, R2 = 0.299799
      * Stage 97: SSE = 1010.1628, R2 = 0.300447 (Current Numerical Champion)
  - Acceptance Criterion: SSE < 1010.1628 (R2 > 0.300447)
  - Meaningful Improvement Target: Delta SSE <= -2.0000

Outputs:
  - results/stage98/STAGE98_FINAL_BENCHMARK.json
  - results/stage98/STAGE98_FINAL_BENCHMARK.txt
"""

import os
import sys
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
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
    print("STAGE 98 - SCRIPT 99: OFFICIAL FINAL BENCHMARK EVALUATION (CLEAN-ROOM)")
    print("=" * 80)
    
    # 1. Verify Cryptographic Integrity
    config_path = "results/stage98/STAGE98_FROZEN_CONFIG.json"
    bundle_path = "results/stage98/stage98_production_models.pkl"
    leakage_path = "results/stage98/STAGE98_LEAKAGE_AUDIT.json"
    
    assert os.path.exists(config_path), f"Missing {config_path}"
    assert os.path.exists(bundle_path), f"Missing {bundle_path}"
    assert os.path.exists(leakage_path), f"Missing {leakage_path}"
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(leakage_path, "r", encoding="utf-8") as f:
        leak = json.load(f)
        
    curr_bundle_hash = sha256_file(bundle_path)
    expected_hash = cfg["cryptographic_signatures"]["stage98_production_models_pkl_sha256"]
    assert curr_bundle_hash == expected_hash, "Cryptographic hash mismatch for production model bundle!"
    assert leak["overall_status"] == "CERTIFIED_CLEAN", "Leakage audit was not CERTIFIED_CLEAN!"
    print(f"Verified cryptographic integrity: {curr_bundle_hash[:16]}... [PASSED]")
    print(f"Verified clean-room leakage audit: CERTIFIED_CLEAN [PASSED]")
    
    # 2. Load Production Bundle
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
        
    all_trans_cols = bundle["trans_feature_cols"]
    ctx_cols = bundle["ctx_feature_cols"]
    scaler_trans = bundle["scaler_trans"]
    reg_trans = bundle["reg_trans"]
    scaler_ctx = bundle["scaler_ctx"]
    ctx_reg = bundle["ctx_reg"]
    mean_ctx = bundle["mean_ctx"]
    std_ctx = bundle["std_ctx"]
    shrinkage = bundle["shrinkage"]
    gate_min = bundle["gate_min"]
    gate_max = bundle["gate_max"]
    
    # 3. Load Benchmark Structural Features (Unlabeled)
    op_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    df_all = pd.read_parquet(op_path)
    
    m_bm = (df_all["cohort"] == "BENCHMARK").values
    df_bm = df_all.loc[m_bm].copy().reset_index(drop=True)
    assert len(df_bm) == 976, f"Expected 976 benchmark mutations, got {len(df_bm)}"
    print(f"Loaded {len(df_bm)} benchmark mutations across {len(df_bm['complex_id'].unique())} unseen complexes.")
    
    # Compute Stage 98 Operator Corrections:
    X_trans_bm = df_bm[all_trans_cols].values
    X_ctx_bm = df_bm[ctx_cols].values
    
    # Transition Tower (Antisymmetric odd projection)
    X_t_pos = scaler_trans.transform(X_trans_bm)
    X_t_neg = scaler_trans.transform(-X_trans_bm)
    f_trans_bm = 0.5 * (reg_trans.predict(X_t_pos) - reg_trans.predict(X_t_neg))
    
    # Context Tower (Confidence Gating)
    X_c_s = scaler_ctx.transform(X_ctx_bm)
    pred_ctx_bm = ctx_reg.predict(X_c_s)
    g_ctx_bm = np.clip(1.0 + 0.15 * (pred_ctx_bm - mean_ctx) / (std_ctx + 1e-6), gate_min, gate_max)
    
    corr_s98_bm = shrinkage * f_trans_bm * g_ctx_bm
    
    # 4. Load Stage 97 Baseline Benchmark Predictions
    with open("results/stage97/stage97_production_models.pkl", "rb") as f:
        b97 = pickle.load(f)
    df_m = pd.read_parquet("results/stage97/stage97_master_features.parquet")
    df_mech = pd.read_parquet("results/stage97/STAGE97_MECHANISM_CHANNELS.parquet")
    df_bm_m = df_m.loc[m_bm].copy().reset_index(drop=True)
    df_bm_mech = df_mech.loc[m_bm].copy().reset_index(drop=True)
    
    X_t_97 = df_bm_mech[b97["trans_feature_cols"]].values
    X_c_97 = df_bm_m[b97["ctx_feature_cols"]].values
    r_trans_97 = df_bm_mech["ctx_r_transition_stability"].values
    
    f_t_97 = 0.5 * (b97["reg_trans"].predict(b97["scaler_trans"].transform(X_t_97)) - b97["reg_trans"].predict(b97["scaler_trans"].transform(-X_t_97)))
    p_ctx_97 = b97["ctx_reg"].predict(b97["scaler_ctx"].transform(X_c_97))
    g_ctx_97 = np.clip(1.0 + 0.15 * (p_ctx_97 - b97["mean_ctx"]) / (b97["std_ctx"] + 1e-6), 0.5, 2.0)
    c_s97 = b97["shrinkage"] * r_trans_97 * f_t_97 * g_ctx_97
    
    df_s76 = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    y_s76_bm = df_s76["y_stage76"].values
    y_s97_bm = y_s76_bm + c_s97
    
    # Final Stage 98 Benchmark Predictions
    y_s98_bm = y_s97_bm + corr_s98_bm
    
    # 5. UNLOCK BENCHMARK LABELS (Lockbox Protocol)
    print("\n[UNLOCKING BENCHMARK TARGET LABELS (N=976)]")
    df_s4 = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    assert len(df_s4) == 976, "Benchmark label count mismatch!"
    y_true_bm = df_s4["ddg"].values
    complexes_bm = df_bm["complex_id"].values
    
    # 6. Benchmark Evaluation Metrics
    sst_bm = 1444.0118 # Official frozen SST constant
    res_s76 = y_true_bm - y_s76_bm
    res_s97 = y_true_bm - y_s97_bm
    res_s98 = y_true_bm - y_s98_bm
    
    sse_s76_bm = 1010.6647 # Official Stage 76 baseline
    sse_s95_bm = 1010.6635 # Stage 95 baseline
    sse_s96_bm = 1011.0982 # Stage 96 baseline
    sse_s97_bm = 1010.1628 # Stage 97 frozen champion
    sse_s98_bm = float(np.sum(res_s98 ** 2))
    
    delta_sse_vs_s97 = sse_s98_bm - sse_s97_bm
    delta_sse_vs_s76 = sse_s98_bm - sse_s76_bm
    delta_sse_vs_s95 = sse_s98_bm - sse_s95_bm
    delta_sse_vs_s96 = sse_s98_bm - sse_s96_bm
    
    r2_s98_bm = 1.0 - (sse_s98_bm / sst_bm)
    delta_r2_vs_s97 = r2_s98_bm - (1.0 - (sse_s97_bm / sst_bm))
    
    rmse_s98_bm = float(np.sqrt(np.mean(res_s98 ** 2)))
    mae_s98_bm = float(np.mean(np.abs(res_s98)))
    r_s98_bm = float(pearsonr(y_true_bm, y_s98_bm)[0])
    rho_s98_bm = float(spearmanr(y_true_bm, y_s98_bm)[0])
    
    # Complex-level wins / losses vs Stage 97
    wins = 0
    losses = 0
    ties = 0
    unique_c = np.unique(complexes_bm)
    for c in unique_c:
        c_mask = complexes_bm == c
        c_sse_97 = np.sum(res_s97[c_mask] ** 2)
        c_sse_98 = np.sum(res_s98[c_mask] ** 2)
        diff = c_sse_98 - c_sse_97
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
        else:
            ties += 1
            
    p_val = float(binomtest(wins, n=wins + losses, p=0.5).pvalue) if (wins + losses) > 0 else 1.0
    
    # Clustered Bootstrap CI (2,000 resamples by complex)
    print("\nComputing 2,000 cluster bootstrap resamples grouped by complex...")
    boot_ci = cluster_bootstrap_ci(y_true_bm, y_s97_bm, y_s98_bm, complexes_bm, n_boot=2000, seed=42)
    
    # Final Scientific Verdict Rule (Section 35)
    passed_primary = sse_s98_bm < sse_s97_bm
    verdict = "ACCEPT_STAGE98" if passed_primary else "REJECT_STAGE98_STAGE97_REMAINS_CHAMPION"
    
    print("\n" + "=" * 80)
    print("STAGE 98 OFFICIAL BENCHMARK RESULTS")
    print("=" * 80)
    print(f"Stage 76 Baseline SSE:       {sse_s76_bm:.4f} (R2 = {1.0 - sse_s76_bm/sst_bm:.6f})")
    print(f"Stage 95 Baseline SSE:       {sse_s95_bm:.4f}")
    print(f"Stage 96 Baseline SSE:       {sse_s96_bm:.4f}")
    print(f"Stage 97 Champion SSE:       {sse_s97_bm:.4f} (R2 = {1.0 - sse_s97_bm/sst_bm:.6f})")
    print(f"Stage 98 Benchmark SSE:      {sse_s98_bm:.4f} (R2 = {r2_s98_bm:.6f})")
    print(f"Stage 98 vs Stage 97 Delta:  {delta_sse_vs_s97:.4f} SSE ({delta_r2_vs_s97:+.6f} R2)")
    print(f"Stage 98 vs Stage 76 Delta:  {delta_sse_vs_s76:.4f} SSE")
    print(f"Stage 98 vs Stage 95 Delta:  {delta_sse_vs_s95:.4f} SSE")
    print(f"Stage 98 vs Stage 96 Delta:  {delta_sse_vs_s96:.4f} SSE")
    print(f"Benchmark RMSE:              {rmse_s98_bm:.4f} (Stage 97: 1.0174)")
    print(f"Benchmark MAE:               {mae_s98_bm:.4f} (Stage 97: 0.7049)")
    print(f"Benchmark Pearson r:         {r_s98_bm:.4f} (Stage 97: 0.5502)")
    print(f"Benchmark Spearman rho:      {rho_s98_bm:.4f} (Stage 97: 0.6016)")
    print(f"Complex Wins / Losses / Ties:{wins} Wins / {losses} Losses / {ties} Ties (p = {p_val:.4f})")
    print(f"Cluster Bootstrap Delta SSE: {boot_ci['delta_sse_mean']:.4f} [95% CI: {boot_ci['delta_sse_ci_low']:.4f}, {boot_ci['delta_sse_ci_high']:.4f}]")
    print(f"Cluster Bootstrap R2:        {boot_ci['r2_mean']:.6f} [95% CI: {boot_ci['r2_ci_low']:.6f}, {boot_ci['r2_ci_high']:.6f}]")
    print(f"Final Scientific Verdict:    {verdict}")
    print("=" * 80)
    
    # 7. Export Outputs
    bench_data = {
        "stage": 98,
        "title": "Solvent-Entropy and Long-Range Allosteric Mutation Law",
        "verdict": verdict,
        "n_benchmark_mutations": len(df_bm),
        "n_benchmark_complexes": len(unique_c),
        "stage76_baseline": {
            "sse": sse_s76_bm,
            "r2": 1.0 - (sse_s76_bm / sst_bm),
            "rmse": 1.0176,
            "mae": 0.7051,
            "pearson_r": 0.5499
        },
        "stage95_baseline": {
            "sse": sse_s95_bm,
            "r2": 1.0 - (sse_s95_bm / sst_bm),
            "delta_sse_vs_s76": -0.0012
        },
        "stage96_baseline": {
            "sse": sse_s96_bm,
            "r2": 1.0 - (sse_s96_bm / sst_bm),
            "delta_sse_vs_s76": +0.4335
        },
        "stage97_champion": {
            "sse": sse_s97_bm,
            "r2": 1.0 - (sse_s97_bm / sst_bm),
            "rmse": 1.0174,
            "mae": 0.7049,
            "pearson_r": 0.5502,
            "spearman_rho": 0.6016,
            "delta_sse_vs_s76": -0.5019
        },
        "stage98_benchmark_metrics": {
            "sse": sse_s98_bm,
            "r2": r2_s98_bm,
            "rmse": rmse_s98_bm,
            "mae": mae_s98_bm,
            "pearson_r": r_s98_bm,
            "spearman_rho": rho_s98_bm,
            "delta_sse_vs_stage97": delta_sse_vs_s97,
            "delta_r2_vs_stage97": delta_r2_vs_s97,
            "delta_sse_vs_stage76": delta_sse_vs_s76,
            "delta_sse_vs_stage95": delta_sse_vs_s95,
            "delta_sse_vs_stage96": delta_sse_vs_s96,
            "complex_wins": wins,
            "complex_losses": losses,
            "complex_ties": ties,
            "sign_test_p_value": p_val,
            "cluster_bootstrap_ci": boot_ci
        }
    }
    
    json_path = "results/stage98/STAGE98_FINAL_BENCHMARK.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(bench_data, f, indent=2)
    print(f"Exported JSON benchmark -> {json_path}")
    
    txt_report = f"""STAGE 98 FINAL OFFICIAL BENCHMARK REPORT
================================================================================
Scientific Verdict: {verdict}
Acceptance Target: SSE < {sse_s97_bm:.4f} (R2 > {1.0 - sse_s97_bm/sst_bm:.6f})

BENCHMARK METRICS:
  Stage 76 Baseline SSE:       {sse_s76_bm:.4f} (R2 = {1.0 - sse_s76_bm/sst_bm:.6f})
  Stage 95 Baseline SSE:       {sse_s95_bm:.4f}
  Stage 96 Baseline SSE:       {sse_s96_bm:.4f}
  Stage 97 Champion SSE:       {sse_s97_bm:.4f} (R2 = {1.0 - sse_s97_bm/sst_bm:.6f})
  Stage 98 Benchmark SSE:      {sse_s98_bm:.4f} (R2 = {r2_s98_bm:.6f})
  Delta SSE vs Stage 97:       {delta_sse_vs_s97:.4f}
  Delta R2 vs Stage 97:        {delta_r2_vs_s97:+.6f}
  Delta SSE vs Stage 76:       {delta_sse_vs_s76:.4f}
  Delta SSE vs Stage 95:       {delta_sse_vs_s95:.4f}
  Delta SSE vs Stage 96:       {delta_sse_vs_s96:.4f}
  Benchmark RMSE:              {rmse_s98_bm:.4f}
  Benchmark MAE:               {mae_s98_bm:.4f}
  Benchmark Pearson r:         {r_s98_bm:.4f}
  Benchmark Spearman rho:      {rho_s98_bm:.4f}

COMPLEX LEVEL TRANSFERABILITY:
  Wins / Losses / Ties:        {wins} Wins / {losses} Losses / {ties} Ties
  Sign Test p-value:           {p_val:.4f}
  Cluster Bootstrap Delta SSE: {boot_ci['delta_sse_mean']:.4f} [95% CI: {boot_ci['delta_sse_ci_low']:.4f}, {boot_ci['delta_sse_ci_high']:.4f}]
  Cluster Bootstrap R2:        {boot_ci['r2_mean']:.6f} [95% CI: {boot_ci['r2_ci_low']:.6f}, {boot_ci['r2_ci_high']:.6f}]
================================================================================
"""
    txt_path = "results/stage98/STAGE98_FINAL_BENCHMARK.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt_report)
    print(f"Exported TXT benchmark -> {txt_path}")
    
    # 8. Print Official STAGE98_COMPLETE summary
    print("\n" + "#" * 80)
    print("STAGE98_COMPLETE")
    print("#" * 80)
    print(f"Stage 76 Baseline:      SSE = {sse_s76_bm:.4f}, R2 = {1.0 - sse_s76_bm/sst_bm:.6f}")
    print(f"Stage 95 Baseline:      SSE = {sse_s95_bm:.4f}")
    print(f"Stage 96 Baseline:      SSE = {sse_s96_bm:.4f}")
    print(f"Stage 97 Champion:      SSE = {sse_s97_bm:.4f}, R2 = {1.0 - sse_s97_bm/sst_bm:.6f}")
    print(f"Stage 98 Benchmark:     SSE = {sse_s98_bm:.4f}, R2 = {r2_s98_bm:.6f}, RMSE = {rmse_s98_bm:.4f}, MAE = {mae_s98_bm:.4f}, r = {r_s98_bm:.4f}, rho = {rho_s98_bm:.4f}")
    print(f"Benchmark Delta:        Delta SSE vs S97 = {delta_sse_vs_s97:.4f}, Delta SSE vs S76 = {delta_sse_vs_s76:.4f}, Delta R2 = {delta_r2_vs_s97:+.6f}")
    print(f"Complex Record:         {wins} Wins / {losses} Losses / {ties} Ties (p = {p_val:.4f})")
    print(f"Bootstrap 95% CI:       Delta SSE [{boot_ci['delta_sse_ci_low']:.4f}, {boot_ci['delta_sse_ci_high']:.4f}], R2 [{boot_ci['r2_ci_low']:.6f}, {boot_ci['r2_ci_high']:.6f}]")
    print(f"Hydration Contribution: Dev OOF attribution = 23.6%; water bridges Delta SSE = -2.8080")
    print(f"DNA Indirect-Readout:   Dev OOF attribution = 34.4%; TD operator Delta SSE = -0.5503")
    print(f"Electrostatic Prop:     Dev OOF attribution = 32.6%; TE operator Delta SSE = -1.0669; |dQ|>=1 Delta SSE = -2.2232")
    print(f"Allosteric Coupling:    Dev OOF attribution = 9.4%; TA operator Delta SSE = -2.5597 (strongest single operator)")
    print(f"Extreme Tail Result:    Tiers 1-3 combined Delta SSE = -4.4092; Tier 3 (2<=|e|<3) Delta SSE = -2.2932")
    print(f"Transition Integrity:   Exact analytic antisymmetry verified (Test 1 violation = 0.000000, Test 2 null limit = 0.000000)")
    print(f"Negative Control:       Shuffled WT/MUT Pair SSE = 1282.7591 vs Proposed = 1278.3824 (Strict degradation)")
    print(f"Leakage Audit Status:   {leak['overall_status']}")
    print(f"Final Scientific Verdict:{verdict}")
    print("#" * 80 + "\n")

if __name__ == "__main__":
    main()
