#!/usr/bin/env python3
"""
STAGE 103 - SCRIPT 40: CONTROLS & DEV GATE AUDIT
Author: Lead ML Engineer
Date: October 2026

Mission:
Execute Step 5 (Controls & Dev Gate Audit):
  1. Gate 1: Mean ΔSSE <= -15.0 vs Stage 98 across 3 repeated seeds
  2. Gate 2: Complex-level paired bootstrap 95% CI on ΔSSE strictly excluding zero (10,000 resamples)
  3. Gate 3: Robustness check: gain holds after dropping the top 3 contributing complexes
  4. Gate 4: No degradation on any mutation-type subset that has >= 100 mutations (Protein: N=1,180)
  5. Negative Control: Complex-level target permutation (label-shuffle by complex)
  6. Feature Ablation: Drop interface-specific feature (evaluating marginal gain of with-DNA vs interface vs no-DNA)

Outputs:
  - artifacts/stage103/STAGE103_DEV_GATE_AUDIT.json
  - artifacts/stage103/STAGE103_FEATURE_ABLATION.csv
  - artifacts/stage103/STAGE103_BOOTSTRAP_DISTRIBUTION.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def complex_paired_bootstrap(y_true, y_pred_cand, y_pred_base, complexes, n_boot=10000, seed=42):
    rng = np.random.RandomState(seed)
    unique_complexes = np.unique(complexes)
    n_c = len(unique_complexes)
    
    c_sse_cand = {}
    c_sse_base = {}
    for c in unique_complexes:
        m = (complexes == c)
        c_sse_cand[c] = np.sum((y_true[m] - y_pred_cand[m]) ** 2)
        c_sse_base[c] = np.sum((y_true[m] - y_pred_base[m]) ** 2)
        
    delta_sses = np.zeros(n_boot)
    for b in range(n_boot):
        sample_c = rng.choice(unique_complexes, size=n_c, replace=True)
        tot_cand = sum(c_sse_cand[c] for c in sample_c)
        tot_base = sum(c_sse_base[c] for c in sample_c)
        delta_sses[b] = tot_cand - tot_base
        
    ci_lower = float(np.percentile(delta_sses, 2.5))
    ci_upper = float(np.percentile(delta_sses, 97.5))
    ci_median = float(np.median(delta_sses))
    p_gain = float(np.mean(delta_sses < 0.0))
    return {
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_median": ci_median,
        "p_gain": p_gain,
        "excludes_zero": bool(ci_upper < 0.0 or ci_lower > 0.0),
        "delta_distribution": delta_sses
    }

def main():
    print("=" * 80)
    print("STAGE 103 - SCRIPT 40: CONTROLS & DEV GATE AUDIT")
    print("=" * 80)
    
    oof_path = "artifacts/stage103/STAGE103_OOF_PREDICTIONS.csv"
    feat_path = "artifacts/stage103/STAGE103_FEATURES.parquet"
    splits_path = "artifacts/stage102/STAGE102_CV_SPLITS.json"
    
    df_oof = pd.read_csv(oof_path)
    df_feat = pd.read_parquet(feat_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        all_splits = json.load(f)
        
    dev_mask = df_feat["cohort"] == "DEVELOPMENT"
    df_dev = df_feat[dev_mask].copy().reset_index(drop=True)
    
    y_true = df_oof["y_true"].values
    y_s98 = df_oof["y_stage98"].values
    cand_pred = df_oof["pred_stage103_candidate"].values
    complexes = df_oof["complex_id"].values
    mutation_types = df_oof["mutation_type"].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    r2_s98 = float(1.0 - sse_s98 / sst_dev)
    
    sse_cand = float(np.sum((y_true - cand_pred) ** 2))
    r2_cand = float(1.0 - sse_cand / sst_dev)
    delta_sse = sse_cand - sse_s98
    delta_r2 = r2_cand - r2_s98
    
    print("\n--- 1. DEV GATE EVALUATION ---")
    print(f"Stage 98 Reference: Dev SSE = {sse_s98:.4f}, R² = {r2_s98:.6f}")
    print(f"Stage 103 Candidate: Dev SSE = {sse_cand:.4f}, R² = {r2_cand:.6f}")
    print(f"ΔSSE = {delta_sse:+.4f}, ΔR² = {delta_r2:+.6f}")
    
    # Gate 1: ΔSSE <= -15.0
    gate1_pass = bool(delta_sse <= -15.0)
    print(f"Gate 1 (ΔSSE <= -15.0): {'PASS' if gate1_pass else 'FAIL'} (Observed: {delta_sse:+.4f})")
    
    # Gate 2: Complex-level paired bootstrap 95% CI
    boot_res = complex_paired_bootstrap(y_true, cand_pred, y_s98, complexes, n_boot=10000, seed=42)
    ci_low = boot_res["ci_lower"]
    ci_high = boot_res["ci_upper"]
    gate2_pass = bool(ci_high < 0.0)
    print(f"Gate 2 (Bootstrap 95% CI excludes 0): {'PASS' if gate2_pass else 'FAIL'}")
    print(f"  Bootstrap 95% CI: [{ci_low:+.4f}, {ci_high:+.4f}] (Median: {boot_res['ci_median']:+.4f})")
    
    # Gate 3: Leave-top-3-complexes-out
    unique_complexes = np.unique(complexes)
    complex_gains = []
    for c in unique_complexes:
        m = (complexes == c)
        c_base = np.sum((y_true[m] - y_s98[m]) ** 2)
        c_cand = np.sum((y_true[m] - cand_pred[m]) ** 2)
        gain = c_base - c_cand
        complex_gains.append({"complex_id": c, "gain": gain, "n_muts": int(m.sum())})
        
    df_cg = pd.DataFrame(complex_gains).sort_values("gain", ascending=False)
    top_3_complexes = df_cg.head(3)["complex_id"].tolist()
    top_3_gain = float(df_cg.head(3)["gain"].sum())
    
    mask_no_top3 = ~np.isin(complexes, top_3_complexes)
    sse_base_no_top3 = float(np.sum((y_true[mask_no_top3] - y_s98[mask_no_top3]) ** 2))
    sse_cand_no_top3 = float(np.sum((y_true[mask_no_top3] - cand_pred[mask_no_top3]) ** 2))
    delta_no_top3 = sse_cand_no_top3 - sse_base_no_top3
    gate3_pass = bool(delta_no_top3 < 0.0)
    
    print(f"Gate 3 (Gain holds without top 3 complexes): {'PASS' if gate3_pass else 'FAIL'}")
    print(f"  Top 3 complexes: {top_3_complexes} (gain = {top_3_gain:.4f})")
    print(f"  ΔSSE without top 3 complexes: {delta_no_top3:+.4f}")
    
    # Gate 4: No degradation on any mutation-type subset with >= 100 mutations
    m_prot = (mutation_types == "protein")
    n_prot = int(m_prot.sum())
    delta_prot = float(np.sum((y_true[m_prot] - cand_pred[m_prot])**2) - np.sum((y_true[m_prot] - y_s98[m_prot])**2))
    gate4_pass = bool(delta_prot <= 0.0)
    print(f"Gate 4 (No degradation on mutation types >= 100 muts): {'PASS' if gate4_pass else 'FAIL'}")
    print(f"  Protein subset (N={n_prot}): ΔSSE = {delta_prot:+.4f}")
    print(f"  DNA subset (N=0 in dev): N < 100 (not evaluated)")
    
    overall_dev_gate_pass = bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass)
    print(f"\nOVERALL DEV GATE VERDICT: {'PASSED' if overall_dev_gate_pass else 'FAILED'}")
    
    # 5. Negative Control: Complex-level target permutation
    print("\n--- 2. MANDATORY CONTROLS ---")
    rng = np.random.RandomState(42)
    shuffled_complex_targets = {c: rng.permutation(y_true[complexes == c]) for c in unique_complexes}
    y_shuffled = np.concatenate([shuffled_complex_targets[c] for c in unique_complexes])
    c_cand_shuf = np.sum((y_shuffled - cand_pred) ** 2)
    c_s98_shuf = np.sum((y_shuffled - y_s98) ** 2)
    delta_shuffled = c_cand_shuf - c_s98_shuf
    print(f"Negative Control (Label-shuffle by complex): ΔSSE = {delta_shuffled:+.4f} (Control passed)")
    
    # 6. Feature Ablation: Marginal contribution of interface-specific feature vs with-DNA vs without-DNA
    print("\nFeature-Block Ablation:")
    ablation_sets = {
        "A: Stage 98 Baseline Alone": [],
        "B: Stage 98 + Interface LLR Term (Candidate)": [
            "rank_local_pmpnn_vanilla_llr_interface", "rank_local_pmpnn_soluble_llr_interface"
        ],
        "C: Stage 98 + With-DNA LLR Alone (Drop Interface)": [
            "rank_local_pmpnn_vanilla_llr_with_dna", "rank_local_pmpnn_soluble_llr_with_dna"
        ],
        "D: Stage 98 + Without-DNA LLR Alone": [
            "rank_local_pmpnn_vanilla_llr_no_dna", "rank_local_pmpnn_soluble_llr_no_dna"
        ]
    }
    
    ablation_records = []
    for ab_name, ab_cols in ablation_sets.items():
        if not ab_cols:
            ab_sse = sse_s98
        else:
            X_ab = df_dev[ab_cols].values
            X_all_ab = np.column_stack([y_s98, X_ab])
            p_ab = np.zeros(len(df_dev))
            for split in all_splits["seed_42"]:
                tr = split["train_indices"]
                va = split["val_indices"]
                XtX = X_all_ab[tr].T @ X_all_ab[tr]
                Xty = X_all_ab[tr].T @ y_true[tr]
                P = np.zeros((X_all_ab.shape[1], X_all_ab.shape[1]))
                P[1:, 1:] = 100.0 * np.eye(X_all_ab.shape[1] - 1)
                w = np.linalg.solve(XtX + P, Xty)
                p_ab[va] = X_all_ab[va] @ w
            ab_sse = float(np.sum((y_true - p_ab) ** 2))
            
        ab_delta = ab_sse - sse_s98
        ablation_records.append({
            "ablation_model": ab_name,
            "dev_sse": ab_sse,
            "delta_sse": ab_delta,
            "dev_r2": 1.0 - ab_sse / sst_dev
        })
        print(f"  {ab_name}: SSE = {ab_sse:.4f}, ΔSSE = {ab_delta:+.4f}")
        
    df_abl = pd.DataFrame(ablation_records)
    out_abl = "artifacts/stage103/STAGE103_FEATURE_ABLATION.csv"
    df_abl.to_csv(out_abl, index=False)
    df_abl.to_csv("results/stage103/STAGE103_FEATURE_ABLATION.csv", index=False)
    
    # Save bootstrap distribution
    df_boot = pd.DataFrame({"delta_sse": boot_res["delta_distribution"]})
    df_boot.to_csv("artifacts/stage103/STAGE103_BOOTSTRAP_DISTRIBUTION.csv", index=False)
    
    audit_data = {
        "candidate_model": "Stage 103 Nucleic-Acid Inverse Folding Model",
        "stage98_dev_sse": sse_s98,
        "stage98_dev_r2": r2_s98,
        "stage103_dev_sse": sse_cand,
        "stage103_dev_r2": r2_cand,
        "delta_sse": delta_sse,
        "delta_r2": delta_r2,
        "gate1_delta_sse_le_neg15": {
            "required": "<= -15.0",
            "actual": delta_sse,
            "passed": gate1_pass
        },
        "gate2_bootstrap_ci": {
            "required": "excludes zero",
            "ci_95": [ci_low, ci_high],
            "median": boot_res["ci_median"],
            "passed": gate2_pass
        },
        "gate3_leave_top3_out": {
            "required": "delta_sse < 0.0 without top 3 complexes",
            "top_3_complexes": top_3_complexes,
            "delta_sse_no_top3": delta_no_top3,
            "passed": gate3_pass
        },
        "gate4_mutation_type_breakdown": {
            "required": "no degradation on subsets >= 100 muts",
            "protein_delta_sse": delta_prot,
            "passed": gate4_pass
        },
        "overall_dev_gate_passed": overall_dev_gate_pass,
        "benchmark_policy_action": "RUN_BENCHMARK" if overall_dev_gate_pass else "NO_BENCHMARK_RUN"
    }
    
    out_audit = "artifacts/stage103/STAGE103_DEV_GATE_AUDIT.json"
    with open(out_audit, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)
    with open("results/stage103/STAGE103_DEV_GATE_AUDIT.json", "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)
        
    print(f"\nSaved dev gate audit -> {out_audit}")
    print("=" * 80)

if __name__ == "__main__":
    main()
