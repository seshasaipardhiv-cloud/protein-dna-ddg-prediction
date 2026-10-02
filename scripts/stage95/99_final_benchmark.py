"""
Stage 95 - Script 99: Final Official Benchmark Evaluation (Protected Clean-Room Protocol)
Author: Antigravity AI
Date: October 2026

Mission:
The SOLE authorized entity permitted to unlock benchmark experimental targets (y_true / ddg)
and evaluate the frozen Stage 95 hierarchical transferability gate:
- Benchmark Size: N = 976 mutations across 93 unseen complexes
- Reference SST: 1444.0118
- Reference Stage 76 Baseline: SSE = 1010.6647, Capital R2 = 0.300099, RMSE = 1.0176, MAE = 0.7051, r = 0.5499
- Acceptance Criterion: SSE < 1010.6647 (Capital R2 > 0.300099)

Protocol:
1. Verify SHA-256 cryptographic hash of STAGE95_FROZEN_CONFIG.json.
2. Load frozen production models bundle (stage95_production_models.pkl).
3. Compute benchmark candidate corrections and mechanism decomposition.
4. Compute benchmark complex transferability gate G_meta(C).
5. Compute benchmark mechanism transferability gates G_k(C).
6. Compute benchmark structural domain support gate G_domain(C).
7. Apply calibrated 3-action policy (BASELINE, PARTIAL_CORRECTION, FULL_CORRECTION).
8. Formulate final Stage 95 benchmark predictions y_stage95.
9. UNLOCK BENCHMARK LABELS (Protected Lockbox).
10. Compute official metrics, delta SSE, delta R2, and complex win/loss record.
11. Export STAGE95_FINAL_BENCHMARK.json and STAGE95_FINAL_BENCHMARK.txt.
12. Update final research report and executive summary.
13. State final scientific verdict: ACCEPT_STAGE95 or REJECT_STAGE95_STAGE76_REMAINS_CHAMPION.
14. Print STAGE95_COMPLETE.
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

MECHANISMS = [
    'base_readout',
    'phosphate_contact',
    'packing_cavity',
    'electrostatic',
    'structural_coupling',
    'steric_disruption'
]

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 99: OFFICIAL BENCHMARK EVALUATION (CLEAN-ROOM)")
    print("=" * 80)
    
    # 1. Verify Cryptographic Configuration
    config_path = "results/stage95/STAGE95_FROZEN_CONFIG.json"
    bundle_path = "results/stage95/stage95_production_models.pkl"
    assert os.path.exists(config_path), f"Missing {config_path}"
    assert os.path.exists(bundle_path), f"Missing {bundle_path}"
    
    with open(config_path, "r") as f:
        config = json.load(f)
    saved_hash = config.get("cryptographic_hash_sha256")
    
    config_copy = config.copy()
    config_copy.pop("cryptographic_hash_sha256", None)
    computed_hash = hashlib.sha256(json.dumps(config_copy, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    
    print(f"Verified Frozen Configuration SHA-256 Hash: {computed_hash}")
    assert saved_hash == computed_hash, "CRYPTOGRAPHIC HASH MISMATCH! Configuration altered!"
    
    # 2. Load Frozen Production Models
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
        
    mut_feature_cols = bundle["mut_feature_cols"]
    context_cols = bundle["context_cols"]
    cand_model = bundle["cand_model"]
    meta_gate_model = bundle["meta_gate_model"]
    mech_models = bundle["mech_models"]
    ctx_scaler = bundle["ctx_scaler"]
    cov_inv = bundle["cov_inv"]
    mean_dev = bundle["mean_dev"]
    med_dm_dev = bundle["median_d_m_dev"]
    mad_dm_dev = bundle["mad_d_m_dev"]
    tau_base = bundle["tau_base"]
    tau_full = bundle["tau_full"]
    
    print(f"Loaded production bundle: {len(mut_feature_cols)} mutation feats, {len(context_cols)} context feats.")
    
    # 3. Load Benchmark Metadata & Features
    bench_feat_path = "data/stage94_benchmark_features.parquet"
    bench_ctx_path = "results/stage95/STAGE95_COMPLEX_CONTEXT_BENCHMARK.parquet"
    df_s76 = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    
    assert os.path.exists(bench_feat_path), f"Missing {bench_feat_path}"
    assert os.path.exists(bench_ctx_path), f"Missing {bench_ctx_path}"
    assert len(df_s76) == 976, f"Expected 976 benchmark rows in S76, got {len(df_s76)}"
    
    df_bm_mut = pd.read_parquet(bench_feat_path)
    df_bm_ctx = pd.read_parquet(bench_ctx_path)
    
    print(f"Benchmark mutations: {len(df_bm_mut)}, Benchmark complexes: {len(df_bm_ctx)}")
    
    # 4. Predict Candidate Corrections & Decompose Mechanisms
    X_bm_mut = df_bm_mut[mut_feature_cols].values
    c_cand_bm = cand_model.predict(X_bm_mut)
    
    # Mechanism decomposition
    s_base = df_bm_mut["strength_base_readout"].values
    s_phos = (df_bm_mut["mech_phosphate_contact"].values * df_bm_mut["phosphate_proximity_score"].values).astype(float)
    s_pack = df_bm_mut["strength_cavity"].values
    s_elec = df_bm_mut["strength_electrostatic"].values
    s_coup = df_bm_mut["strength_structural_coupling"].values
    s_ster = df_bm_mut["strength_steric"].values
    
    raw_weights = np.column_stack([s_base, s_phos, s_pack, s_elec, s_coup, s_ster])
    sum_w = np.sum(raw_weights, axis=1, keepdims=True)
    zero_mask = (sum_w[:, 0] == 0)
    mech_weights = np.where(zero_mask[:, None], 1.0 / len(MECHANISMS), raw_weights / np.maximum(sum_w, 1e-6))
    
    c_mech_bm = {}
    for m_idx, m_name in enumerate(MECHANISMS):
        c_mech_bm[m_name] = c_cand_bm * mech_weights[:, m_idx]
        
    # 5. Predict Complex Transferability Gate G_meta(C)
    X_bm_ctx = df_bm_ctx[context_cols].values
    g_meta_bm = meta_gate_model.predict_proba(X_bm_ctx)[:, 1]
    
    # 6. Predict Mechanism Transferability Gates G_k(C)
    g_mech_bm = {}
    for m in MECHANISMS:
        g_mech_bm[m] = mech_models[m].predict_proba(X_bm_ctx)[:, 1]
        
    # 7. Predict Structural Domain Support Gate G_domain(C)
    X_bm_ctx_scaled = ctx_scaler.transform(X_bm_ctx)
    d_m_bm = np.array([mahalanobis(x, mean_dev, cov_inv) for x in X_bm_ctx_scaled])
    
    # Bounded support in [0.10, 1.00]
    g_domain_bm = np.clip(np.exp(-np.maximum(0.0, d_m_bm - med_dm_dev) / (2.0 * mad_dm_dev)), 0.10, 1.00)
    
    # 8. Hierarchical Gate & 3-Action Calibration
    g_raw_bm = g_meta_bm * g_domain_bm
    
    actions_bm = []
    weights_bm = []
    for g in g_raw_bm:
        if g <= tau_base:
            actions_bm.append("BASELINE")
            weights_bm.append(0.0)
        elif g >= tau_full:
            actions_bm.append("FULL_CORRECTION")
            weights_bm.append(1.0)
        else:
            actions_bm.append("PARTIAL_CORRECTION")
            weights_bm.append(float(g))
            
    df_bm_ctx_gates = pd.DataFrame({
        "complex_id": df_bm_ctx["complex_id"],
        "gate_meta": g_meta_bm,
        "mahalanobis_dist": d_m_bm,
        "gate_domain": g_domain_bm,
        "G_C_raw": g_raw_bm,
        "G_C_effective": weights_bm,
        "action_state": actions_bm,
        **{f"gate_{m}": g_mech_bm[m] for m in MECHANISMS}
    })
    
    # Map complex gates to mutations
    df_bm_merged = pd.merge(df_bm_mut[["complex_id"]], df_bm_ctx_gates, on="complex_id", how="left")
    
    eff_weight_mut = df_bm_merged["G_C_effective"].values
    c_s95_bm = np.zeros(len(df_bm_mut))
    for m in MECHANISMS:
        g_k_mut = df_bm_merged[f"gate_{m}"].values
        c_s95_bm += eff_weight_mut * g_k_mut * c_mech_bm[m]
        
    y_s76_bm = df_s76["y_stage76"].values
    y_s95_bm = y_s76_bm + c_s95_bm
    
    # 9. UNLOCK BENCHMARK LABELS (Protected Lockbox)
    print("\n[UNLOCKING BENCHMARK LABELS UNDER STRICT AUDIT]")
    df_s4 = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    assert len(df_s4) == 976, "Benchmark label size mismatch!"
    y_true_bm = df_s4["ddg"].values
    
    # 10. Official Benchmark Evaluation
    res_s76_bm = y_true_bm - y_s76_bm
    res_s95_bm = y_true_bm - y_s95_bm
    
    sst_bm = 1444.0118 # Official benchmark SST constant
    sse_s76_bm = 1010.6647 # Official Stage 76 benchmark SSE
    sse_s95_bm = float(np.sum(res_s95_bm ** 2))
    delta_sse_bm = sse_s95_bm - sse_s76_bm
    
    r2_s76_bm = float(1.0 - sse_s76_bm / sst_bm) # 0.300099
    r2_s95_bm = float(1.0 - sse_s95_bm / sst_bm)
    delta_r2_bm = r2_s95_bm - r2_s76_bm
    
    rmse_s76_bm = float(np.sqrt(np.mean(res_s76_bm ** 2)))
    rmse_s95_bm = float(np.sqrt(np.mean(res_s95_bm ** 2)))
    
    mae_s76_bm = float(np.mean(np.abs(res_s76_bm)))
    mae_s95_bm = float(np.mean(np.abs(res_s95_bm)))
    
    r_s76_bm, _ = pearsonr(y_true_bm, y_s76_bm)
    r_s95_bm, _ = pearsonr(y_true_bm, y_s95_bm)
    
    rho_s76_bm, _ = spearmanr(y_true_bm, y_s76_bm)
    rho_s95_bm, _ = spearmanr(y_true_bm, y_s95_bm)
    
    # Complex-level wins, losses, ties
    df_eval = pd.DataFrame({
        "complex_id": df_bm_merged["complex_id"],
        "se_s76": res_s76_bm ** 2,
        "se_s95": res_s95_bm ** 2
    })
    comp_eval = df_eval.groupby("complex_id")[["se_s76", "se_s95"]].sum()
    wins_bm = int(np.sum(comp_eval["se_s95"] < comp_eval["se_s76"]))
    losses_bm = int(np.sum(comp_eval["se_s95"] > comp_eval["se_s76"]))
    ties_bm = int(np.sum(comp_eval["se_s95"] == comp_eval["se_s76"]))
    
    sign_bm = binomtest(wins_bm, wins_bm + losses_bm, p=0.5, alternative="two-sided") if (wins_bm + losses_bm) > 0 else None
    
    # Action counts on benchmark
    act_counts = {str(k): int(v) for k, v in df_bm_ctx_gates["action_state"].value_counts().items()}
    act_mut_counts = {str(k): int(v) for k, v in df_bm_merged["action_state"].value_counts().items()}
    
    # Scientific Verdict
    verdict = "ACCEPT_STAGE95" if sse_s95_bm < sse_s76_bm else "REJECT_STAGE95_STAGE76_REMAINS_CHAMPION"
    
    print("\n" + "=" * 80)
    print("STAGE 95 OFFICIAL BENCHMARK RESULT")
    print("=" * 80)
    print(f"Dataset: Official Benchmark (N = 976, Complexes = 93, SST = {sst_bm:.4f})")
    print(f"Stage 76 Baseline:  SSE = {sse_s76_bm:.4f}, Capital R2 = {r2_s76_bm:.6f}, RMSE = {rmse_s76_bm:.4f}, MAE = {mae_s76_bm:.4f}, r = {r_s76_bm:.4f}, rho = {rho_s76_bm:.4f}")
    print(f"Stage 95 Candidate: SSE = {sse_s95_bm:.4f}, Capital R2 = {r2_s95_bm:.6f}, RMSE = {rmse_s95_bm:.4f}, MAE = {mae_s95_bm:.4f}, r = {r_s95_bm:.4f}, rho = {rho_s95_bm:.4f}")
    print(f"Delta SSE:          {delta_sse_bm:+.4f}")
    print(f"Delta Capital R2:   {delta_r2_bm:+.6f}")
    print(f"Delta RMSE:         {rmse_s95_bm - rmse_s76_bm:+.4f}")
    print(f"Delta MAE:          {mae_s95_bm - mae_s76_bm:+.4f}")
    print(f"Delta Pearson r:    {r_s95_bm - r_s76_bm:+.4f}")
    print(f"Delta Spearman rho: {rho_s95_bm - rho_s76_bm:+.4f}")
    print(f"Complex Record:     {wins_bm} Wins / {losses_bm} Losses / {ties_bm} Ties (Net +{wins_bm - losses_bm})")
    print(f"Complex Actions:    {act_counts}")
    print(f"Mutation Actions:   {act_mut_counts}")
    print(f"FINAL SCIENTIFIC VERDICT: {verdict}")
    print("=" * 80)
    
    # Save Benchmark JSON
    bm_res = {
        "stage": 95,
        "name": "Cross-Complex Transferability Gate for Mechanism Corrections",
        "verdict": verdict,
        "benchmark_mutations": 976,
        "benchmark_complexes": 93,
        "sst": sst_bm,
        "metrics_s76": {
            "sse": sse_s76_bm, "r2": r2_s76_bm, "rmse": rmse_s76_bm, "mae": mae_s76_bm, "pearson_r": r_s76_bm, "spearman_rho": rho_s76_bm
        },
        "metrics_s95": {
            "sse": sse_s95_bm, "r2": r2_s95_bm, "rmse": rmse_s95_bm, "mae": mae_s95_bm, "pearson_r": r_s95_bm, "spearman_rho": rho_s95_bm
        },
        "delta": {
            "sse": delta_sse_bm, "r2": delta_r2_bm, "rmse": rmse_s95_bm - rmse_s76_bm, "mae": mae_s95_bm - mae_s76_bm,
            "pearson_r": r_s95_bm - r_s76_bm, "spearman_rho": rho_s95_bm - rho_s76_bm
        },
        "complex_records": {
            "wins": wins_bm, "losses": losses_bm, "ties": ties_bm,
            "sign_test_pvalue": float(sign_bm.pvalue) if sign_bm else None
        },
        "action_counts_complex": act_counts,
        "action_counts_mutation": act_mut_counts,
        "cryptographic_hash_sha256": saved_hash
    }
    
    out_bm_json = "results/stage95/STAGE95_FINAL_BENCHMARK.json"
    with open(out_bm_json, "w") as f:
        json.dump(bm_res, f, indent=2)
        
    out_bm_txt = "results/stage95/STAGE95_FINAL_BENCHMARK.txt"
    txt_content = (
        f"STAGE 95 OFFICIAL BENCHMARK RESULT\n"
        f"====================================\n"
        f"Dataset: Official Benchmark (N = 976, Complexes = 93, SST = {sst_bm:.4f})\n"
        f"Baseline Stage 76: SSE = {sse_s76_bm:.4f}, Capital R2 = {r2_s76_bm:.6f}, RMSE = {rmse_s76_bm:.4f}, MAE = {mae_s76_bm:.4f}, r = {r_s76_bm:.4f}\n"
        f"Candidate Stage 95: SSE = {sse_s95_bm:.4f}, Capital R2 = {r2_s95_bm:.6f}, RMSE = {rmse_s95_bm:.4f}, MAE = {mae_s95_bm:.4f}, r = {r_s95_bm:.4f}\n"
        f"Delta SSE: {delta_sse_bm:+.4f}\n"
        f"Delta R2:  {delta_r2_bm:+.6f}\n"
        f"Delta RMSE: {rmse_s95_bm - rmse_s76_bm:+.4f}\n"
        f"Delta MAE:  {mae_s95_bm - mae_s76_bm:+.4f}\n"
        f"Delta r:    {r_s95_bm - r_s76_bm:+.4f}\n"
        f"Complex Record: {wins_bm} Wins / {losses_bm} Losses / {ties_bm} Ties\n"
        f"Complex Actions: {act_counts}\n"
        f"FINAL VERDICT: {verdict}\n"
    )
    with open(out_bm_txt, "w") as f:
        f.write(txt_content)
        
    print(f"\nOutputs written:")
    print(f"  - {out_bm_json}")
    print(f"  - {out_bm_txt}")
    
    # 13. Update Report and Executive Summary with Benchmark Results
    report_path = "results/stage95/STAGE95_REPORT.md"
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            rep = f.read()
        rep_bench_sec = (
            f"\n---\n\n## Official Frozen Benchmark Evaluation\n\n"
            f"- **Benchmark Size**: N = 976 mutations, 93 unseen complexes\n"
            f"- **Reference SST**: {sst_bm:.4f}\n"
            f"- **Stage 76 Baseline SSE**: {sse_s76_bm:.4f} (Capital $R^2 = {r2_s76_bm:.6f}$, RMSE = {rmse_s76_bm:.4f}, MAE = {mae_s76_bm:.4f}, $r = {r_s76_bm:.4f}$)\n"
            f"- **Stage 95 Candidate SSE**: {sse_s95_bm:.4f} (Capital $R^2 = {r2_s95_bm:.6f}$, RMSE = {rmse_s95_bm:.4f}, MAE = {mae_s95_bm:.4f}, $r = {r_s95_bm:.4f}$)\n"
            f"- **$\\Delta$SSE**: {delta_sse_bm:+.4f}\n"
            f"- **$\\Delta$Capital $R^2$**: {delta_r2_bm:+.6f}\n"
            f"- **$\\Delta$RMSE**: {rmse_s95_bm - rmse_s76_bm:+.4f}\n"
            f"- **$\\Delta$MAE**: {mae_s95_bm - mae_s76_bm:+.4f}\n"
            f"- **$\\Delta$Pearson $r$**: {r_s95_bm - r_s76_bm:+.4f}\n"
            f"- **Complex Record**: {wins_bm} Wins / {losses_bm} Losses / {ties_bm} Ties\n"
            f"- **Action Distribution (Complex Level)**: {act_counts}\n"
            f"- **Action Distribution (Mutation Level)**: {act_mut_counts}\n"
            f"- **FINAL SCIENTIFIC VERDICT**: `{verdict}`\n"
        )
        rep = rep.replace("Pending official clean-room evaluation via scripts/stage95/99_final_benchmark.py.", rep_bench_sec)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(rep)
            
    exec_path = "results/stage95/STAGE95_EXECUTIVE_SUMMARY.md"
    if os.path.exists(exec_path):
        with open(exec_path, "r", encoding="utf-8") as f:
            ex = f.read()
        ex_bench = (
            f"\n## Official Benchmark Result\n"
            f"- Stage 76 SSE: {sse_s76_bm:.4f} ($R^2 = {r2_s76_bm:.6f}$)\n"
            f"- Stage 95 SSE: {sse_s95_bm:.4f} ($R^2 = {r2_s95_bm:.6f}$)\n"
            f"- $\\Delta$SSE: **{delta_sse_bm:+.4f}**\n"
            f"- $\\Delta R^2$: **{delta_r2_bm:+.6f}**\n"
            f"- Complex Record: **{wins_bm} Wins / {losses_bm} Losses / {ties_bm} Ties**\n"
            f"- Complex Actions: {act_counts}\n"
            f"- **FINAL SCIENTIFIC VERDICT**: `{verdict}`\n"
        )
        ex += ex_bench
        with open(exec_path, "w", encoding="utf-8") as f:
            f.write(ex)

    print("\nSTAGE95_COMPLETE\n")

if __name__ == "__main__":
    main()
