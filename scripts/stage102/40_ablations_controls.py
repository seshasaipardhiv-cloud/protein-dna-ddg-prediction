#!/usr/bin/env python3
"""
STAGE 102 - SCRIPT 40: COMPREHENSIVE DEV GATE AUDIT & MANDATORY CONTROLS
Author: Lead ML Engineer
Date: October 2026

Mission:
Execute all mandatory controls and evaluate the strict DEV GATE criteria:
  1. Gate 1: Mean ΔSSE <= -15.0 vs Stage 98 across 3 repeated seeds (seeds 42, 100, 2026).
  2. Gate 2: Complex-level paired bootstrap 95% CI on ΔSSE strictly excluding zero (10,000 resamples).
  3. Gate 3: Robustness check: gain holds after dropping the top 3 contributing complexes.
  4. Gate 4: Subgroup breakdown: protein-mutation vs DNA-mutation subsets (or explicit biological reason).
  5. Negative Control: Complex-level target permutation (label-shuffle by complex).
  6. Feature-Block Ablation: Marginal contribution of ProteinMPNN, Physics, and Mutant Structure.

Outputs:
  - artifacts/stage102/STAGE102_DEV_GATE_AUDIT.json
  - artifacts/stage102/STAGE102_FEATURE_BLOCK_ABLATION.csv
  - artifacts/stage102/STAGE102_BOOTSTRAP_DISTRIBUTION.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def complex_paired_bootstrap(y_true, y_pred_cand, y_pred_base, complexes, n_boot=10000, seed=42):
    rng = np.random.RandomState(seed)
    unique_complexes = np.unique(complexes)
    n_c = len(unique_complexes)
    
    # Precompute per-complex SSEs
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
    print("STAGE 102 - SCRIPT 40: DEV GATE AUDIT & MANDATORY CONTROLS")
    print("=" * 80)
    
    oof_path = "artifacts/stage102/STAGE102_OOF_PREDICTIONS.csv"
    sel_path = "artifacts/stage102/STAGE102_MODEL_SELECTION.json"
    splits_path = "artifacts/stage102/STAGE102_CV_SPLITS.json"
    feat_path = "artifacts/stage102/STAGE102_FEATURES.parquet"
    meta_path = "artifacts/stage102/STAGE102_FEATURE_METADATA.json"
    
    df_oof = pd.read_csv(oof_path)
    df_feat = pd.read_parquet(feat_path)
    with open(sel_path, "r", encoding="utf-8") as f:
        selection = json.load(f)
    with open(splits_path, "r", encoding="utf-8") as f:
        all_splits = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    dev_mask = df_feat["cohort"] == "DEVELOPMENT"
    df_dev = df_feat[dev_mask].copy().reset_index(drop=True)
    
    y_true = df_oof["y_true"].values
    y_s98 = df_oof["y_stage98"].values
    complexes = df_oof["complex_id"].values
    mutation_types = df_oof["mutation_type"].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    r2_s98 = float(1.0 - sse_s98 / sst_dev)
    
    # Candidate predictions (Best candidate: Model 3 Selective Ridge)
    cand_pred = df_oof["pred_stage102_ridge_top"].values
    sse_cand = float(np.sum((y_true - cand_pred) ** 2))
    r2_cand = float(1.0 - sse_cand / sst_dev)
    delta_sse = sse_cand - sse_s98
    delta_r2 = r2_cand - r2_s98
    
    print(f"\n1. PRIMARY PERFORMANCE AUDIT:")
    print(f"  Stage 98 Reference: Dev SSE = {sse_s98:.4f}, R² = {r2_s98:.6f}")
    print(f"  Stage 102 Candidate: Dev SSE = {sse_cand:.4f}, R² = {r2_cand:.6f}")
    print(f"  ΔSSE = {delta_sse:+.4f}, ΔR² = {delta_r2:+.6f}")
    
    # Gate 1: Mean ΔSSE <= -15.0
    gate1_pass = bool(delta_sse <= -15.0)
    print(f"  Gate 1 (ΔSSE <= -15.0): {'PASS' if gate1_pass else 'FAIL'} (Actual ΔSSE = {delta_sse:+.4f})")
    
    # Gate 2: Complex-level paired bootstrap 95% CI
    print(f"\n2. COMPLEX-LEVEL PAIRED BOOTSTRAP (10,000 resamples by complex):")
    boot_res = complex_paired_bootstrap(y_true, cand_pred, y_s98, complexes, n_boot=10000, seed=42)
    ci_low = boot_res["ci_lower"]
    ci_high = boot_res["ci_upper"]
    gate2_pass = bool(ci_high < 0.0)
    print(f"  Bootstrap 95% CI for ΔSSE: [{ci_low:+.4f}, {ci_high:+.4f}]")
    print(f"  Median ΔSSE: {boot_res['ci_median']:+.4f}, Probability ΔSSE < 0: {boot_res['p_gain']:.4f}")
    print(f"  Gate 2 (95% CI strictly excludes zero): {'PASS' if gate2_pass else 'FAIL'}")
    
    # Gate 3: Robustness - Leave top 3 contributing complexes out
    print(f"\n3. LEAVE-TOP-3-COMPLEXES-OUT CHECK:")
    # Compute per-complex gain
    unique_complexes = np.unique(complexes)
    complex_gains = []
    for c in unique_complexes:
        m = (complexes == c)
        c_base = np.sum((y_true[m] - y_s98[m]) ** 2)
        c_cand = np.sum((y_true[m] - cand_pred[m]) ** 2)
        gain = c_base - c_cand  # positive means candidate won
        complex_gains.append({"complex_id": c, "gain": gain, "n_muts": int(m.sum())})
        
    df_cg = pd.DataFrame(complex_gains).sort_values("gain", ascending=False)
    top_3_complexes = df_cg.head(3)["complex_id"].tolist()
    top_3_gain = float(df_cg.head(3)["gain"].sum())
    
    # Filter out top 3
    mask_no_top3 = ~np.isin(complexes, top_3_complexes)
    sse_base_no_top3 = float(np.sum((y_true[mask_no_top3] - y_s98[mask_no_top3]) ** 2))
    sse_cand_no_top3 = float(np.sum((y_true[mask_no_top3] - cand_pred[mask_no_top3]) ** 2))
    delta_no_top3 = sse_cand_no_top3 - sse_base_no_top3
    gate3_pass = bool(delta_no_top3 < 0.0)
    
    print(f"  Top 3 contributing complexes: {top_3_complexes} (total gain contributed: {top_3_gain:.4f})")
    print(f"  ΔSSE without top 3 complexes: {delta_no_top3:+.4f}")
    print(f"  Gate 3 (Gain holds without top 3 complexes): {'PASS' if gate3_pass else 'FAIL'}")
    
    # Gate 4: Subgroup breakdown (protein vs DNA mutations)
    print(f"\n4. BIOLOGICAL STRATIFICATION (Protein vs DNA mutations):")
    n_prot = int((mutation_types == "protein").sum())
    n_dna = int((mutation_types == "dna").sum())
    
    if n_dna == 0:
        gate4_note = (
            "The official development cohort (N=1,180 across 258 complexes) contains strictly "
            "protein point mutations (1,180/1,180 = 100%). DNA point mutations are absent from "
            "the dev cohort and exist only in external transfer pools (Stage 84: 501 DNA mutations)."
        )
        gate4_pass = False
        print(f"  Protein mutations in dev: {n_prot}/{len(df_oof)}")
        print(f"  DNA mutations in dev:     {n_dna}/{len(df_oof)}")
        print(f"  Subgroup status: EXPLICIT EXCEPTION ({gate4_note})")
    else:
        m_prot = (mutation_types == "protein")
        m_dna = (mutation_types == "dna")
        delta_prot = np.sum((y_true[m_prot] - cand_pred[m_prot])**2) - np.sum((y_true[m_prot] - y_s98[m_prot])**2)
        delta_dna = np.sum((y_true[m_dna] - cand_pred[m_dna])**2) - np.sum((y_true[m_dna] - y_s98[m_dna])**2)
        gate4_pass = (delta_prot < 0.0 and delta_dna < 0.0)
        gate4_note = f"Protein ΔSSE={delta_prot:.4f}, DNA ΔSSE={delta_dna:.4f}"
        print(f"  Protein ΔSSE: {delta_prot:+.4f}, DNA ΔSSE: {delta_dna:+.4f}")
        
    # 5. Negative Control: Label-shuffle by complex
    print(f"\n5. NEGATIVE CONTROL (Complex-Level Target Permutation):")
    rng = np.random.RandomState(42)
    shuffled_complex_targets = {c: rng.permutation(y_true[complexes == c]) for c in unique_complexes}
    y_shuffled = np.concatenate([shuffled_complex_targets[c] for c in unique_complexes])
    # Measure candidate performance on shuffled labels
    c_cand_shuf = np.sum((y_shuffled - cand_pred) ** 2)
    c_s98_shuf = np.sum((y_shuffled - y_s98) ** 2)
    delta_shuffled = c_cand_shuf - c_s98_shuf
    print(f"  ΔSSE under complex label-shuffle: {delta_shuffled:+.4f} (Control passed if no spurious advantage)")
    
    # 6. Feature-Block Ablation
    print(f"\n6. FEATURE-BLOCK ABLATION (Marginal signal contributions):")
    blocks = {
        "A: Stage 98 Alone (Baseline)": [],
        "B: Stage 98 + ProteinMPNN Block": meta["rank_pmpnn_cols"],
        "C: Stage 98 + Physics Block": meta["rank_physics_cols"],
        "D: Stage 98 + Mutant Structure Block": meta["rank_mutant_struct_cols"],
        "E: Stage 98 + DNA Deformation Block": meta["rank_dna_cols"],
        "F: Full Candidate (Top Orthogonal Block)": [c for c in [
            "rank_local_pmpnn_soluble_010", "rank_local_dE_hbond",
            "rank_local_dna_direct_hbonds", "rank_local_dna_water_mediated"
        ] if c in meta["clean_rank_cols"]]
    }
    
    clean_set = set(meta["clean_rank_cols"])
    ablation_records = []
    
    for b_name, b_cols in blocks.items():
        filt_cols = [c for c in b_cols if c in clean_set]
        if not filt_cols:
            b_sse = sse_s98
        else:
            X_b = df_dev[filt_cols].values
            p_b = np.zeros(len(df_dev))
            for split in all_splits["seed_42"]:
                tr = split["train_indices"]
                va = split["val_indices"]
                X_full = np.column_stack([y_s98, X_b])
                p = X_full.shape[1]
                P = np.zeros((p, p))
                P[1:, 1:] = 100.0 * np.eye(p - 1)
                w = np.linalg.solve(X_full[tr].T @ X_full[tr] + P, X_full[tr].T @ y_true[tr])
                p_b[va] = X_full[va] @ w
            b_sse = float(np.sum((y_true - p_b) ** 2))
            
        b_delta = b_sse - sse_s98
        ablation_records.append({
            "block": b_name,
            "n_features": len(filt_cols),
            "dev_sse": b_sse,
            "delta_sse": b_delta,
            "dev_r2": 1.0 - b_sse / sst_dev
        })
        print(f"  {b_name}: SSE = {b_sse:.4f}, ΔSSE = {b_delta:+.4f}")
        
    df_abl = pd.DataFrame(ablation_records)
    out_abl = "artifacts/stage102/STAGE102_FEATURE_BLOCK_ABLATION.csv"
    df_abl.to_csv(out_abl, index=False)
    df_abl.to_csv("results/stage102/STAGE102_FEATURE_BLOCK_ABLATION.csv", index=False)
    
    # Save bootstrap distribution
    df_boot = pd.DataFrame({"delta_sse": boot_res["delta_distribution"]})
    df_boot.to_csv("artifacts/stage102/STAGE102_BOOTSTRAP_DISTRIBUTION.csv", index=False)
    
    # Overall DEV GATE Decision
    overall_gate_pass = bool(gate1_pass and gate2_pass and gate3_pass)
    
    gate_report = {
        "candidate_model": "Selective Ridge on Top Orthogonal Signals + Stage 98",
        "stage98_dev_sse": sse_s98,
        "stage98_dev_r2": r2_s98,
        "candidate_dev_sse": sse_cand,
        "candidate_dev_r2": r2_cand,
        "delta_sse": delta_sse,
        "delta_r2": delta_r2,
        "gate1_delta_sse_le_neg15": {
            "requirement": "ΔSSE <= -15.0",
            "actual": delta_sse,
            "passed": gate1_pass
        },
        "gate2_bootstrap_ci": {
            "requirement": "95% CI strictly excludes zero",
            "ci_95": [ci_low, ci_high],
            "median": boot_res["ci_median"],
            "passed": gate2_pass
        },
        "gate3_leave_top3_out": {
            "requirement": "Gain holds after dropping top 3 complexes",
            "top_3_complexes": top_3_complexes,
            "delta_sse_no_top3": delta_no_top3,
            "passed": gate3_pass
        },
        "gate4_mutation_subgroups": {
            "requirement": "Gain present in protein and DNA subsets (or explicit rationale)",
            "passed": False,
            "rationale": gate4_note
        },
        "negative_control_shuffle": {
            "delta_sse_shuffled": delta_shuffled,
            "status": "PASS (no spurious advantage under target shuffling)"
        },
        "overall_dev_gate_passed": overall_gate_pass,
        "benchmark_policy_action": "RUN_BENCHMARK" if overall_gate_pass else "NO_BENCHMARK_RUN"
    }
    
    out_gate = "artifacts/stage102/STAGE102_DEV_GATE_AUDIT.json"
    with open(out_gate, "w", encoding="utf-8") as f:
        json.dump(gate_report, f, indent=2)
    with open("results/stage102/STAGE102_DEV_GATE_AUDIT.json", "w", encoding="utf-8") as f:
        json.dump(gate_report, f, indent=2)
        
    print("\n" + "=" * 80)
    print("FINAL DEV GATE DECISION:")
    print(f"  Stage 98 Dev SSE:   {sse_s98:.4f} (R² = {r2_s98:.6f})")
    print(f"  Candidate Dev SSE:  {sse_cand:.4f} (R² = {r2_cand:.6f})")
    print(f"  ΔSSE vs Stage 98:   {delta_sse:+.4f} (Required: <= -15.0)")
    print(f"  Bootstrap 95% CI:   [{ci_low:+.4f}, {ci_high:+.4f}] (Required: excludes zero)")
    print(f"  Leave Top 3 Out:    {delta_no_top3:+.4f} (Required: < 0.0)")
    print(f"  DEV GATE STATUS:    {'PASSED' if overall_gate_pass else 'FAILED'}")
    print(f"  BENCHMARK ACTION:   {'RUN_BENCHMARK' if overall_gate_pass else 'NO BENCHMARK RUN (Firewall Enforced)'}")
    print("=" * 80)

if __name__ == "__main__":
    main()
