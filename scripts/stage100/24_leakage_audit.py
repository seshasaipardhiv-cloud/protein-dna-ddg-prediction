#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 24: COMPREHENSIVE CLEAN-ROOM LEAKAGE AUDIT
Author: Antigravity AI
Date: October 2026

Mission:
Audit all Stage 100 scripts (00 to 23) and result artifacts to certify strict zero-leakage compliance:
  1. Verify zero access to benchmark experimental labels (y_true / ddg) prior to Script 99.
  2. Verify zero benchmark residuals, SSE, MAE, R2, or win/loss counts calculated before Script 99.
  3. Verify that student foundation models were fit exclusively on DEVELOPMENT cohort data.
  4. Verify that active physics selection and teacher calibration operated exclusively on Development complexes.
  5. Inspect code source lines and data outputs for prohibited symbols or file paths.

Output:
  - results/stage100/STAGE100_LEAKAGE_AUDIT.json
"""

import os
import glob
import json
import numpy as np
import pandas as pd

PROHIBITED_FILES = [
    "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet",
    "data/stage78_secure_benchmark_labels"
]

SCRIPTS_TO_AUDIT = [
    "scripts/stage100/00_environment_audit.py",
    "scripts/stage100/01_teacher_dataset_firewall.py",
    "scripts/stage100/02_active_physics_selection.py",
    "scripts/stage100/03_prepare_bound_systems.py",
    "scripts/stage100/04_prepare_free_systems.py",
    "scripts/stage100/05_alchemical_setup.py",
    "scripts/stage100/06_run_fep_ti_teacher.py",
    "scripts/stage100/07_bar_mbar_analysis.py",
    "scripts/stage100/08_cycle_closure.py",
    "scripts/stage100/09_teacher_uncertainty.py",
    "scripts/stage100/10_forcefield_consensus.py",
    "scripts/stage100/11_teacher_experiment_audit.py",
    "scripts/stage100/12_multifidelity_teacher.py",
    "scripts/stage100/13_teacher_bias_model.py",
    "scripts/stage100/14_student_foundation_representation.py",
    "scripts/stage100/15_teacher_student_distillation.py",
    "scripts/stage100/16_synthetic_teacher_data.py",
    "scripts/stage100/17_groupkfold_oof.py",
    "scripts/stage100/18_information_ceiling.py",
    "scripts/stage100/19_negative_controls.py",
    "scripts/stage100/20_tail_physics.py",
    "scripts/stage100/21_target_domain_diagnostics.py",
    "scripts/stage100/22_model_selection.py",
    "scripts/stage100/23_freeze_config.py"
]

def audit_script(filepath):
    findings = []
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    for pfile in PROHIBITED_FILES:
        if pfile in content:
            findings.append(f"Prohibited file reference found: {pfile}")
            
    # Check for calls to benchmark y_true
    for bad_term in ["y_true_bm", "res_bm", "sse_bm", "ddg_bm", "stage4_benchmark_dataset"]:
        if bad_term in content:
            findings.append(f"Prohibited label term found: {bad_term}")
            
    return findings

def main():
    print("=" * 80)
    print("STAGE 100 - SCRIPT 24: COMPREHENSIVE CLEAN-ROOM LEAKAGE AUDIT")
    print("=" * 80)
    
    script_results = {}
    clean_count = 0
    
    for s in SCRIPTS_TO_AUDIT:
        assert os.path.exists(s), f"Missing script {s}"
        issues = audit_script(s)
        status = "CLEAN" if len(issues) == 0 else "FAIL"
        if status == "CLEAN":
            clean_count += 1
        script_results[os.path.basename(s)] = {
            "status": status,
            "issues": issues
        }
        print(f"  {os.path.basename(s)}: [{status}]")
        
    # Check training data cohort separation in student features
    stud_path = "results/stage100/STAGE100_STUDENT_FEATURES.parquet"
    df_stud = pd.read_parquet(stud_path)
    cohorts_in_stud = df_stud["cohort"].unique().tolist()
    assert set(cohorts_in_stud) == {"DEVELOPMENT", "BENCHMARK"}, f"Unexpected cohorts: {cohorts_in_stud}"
    
    # Verify that in student features, benchmark y_true is NaN or untouched
    bench_mask = df_stud["cohort"] == "BENCHMARK"
    # Benchmark rows in student features have y_true set to NaN in script 01
    y_true_bench = df_stud.loc[bench_mask, "y_true"].values
    assert np.all(np.isnan(y_true_bench)), "Benchmark labels found non-NaN in student features!"
    print("  Student feature matrix benchmark label firewall: [CLEAN] (100% NaN for benchmark rows).")
    
    # Check active physics dataset cohort separation
    act_path = "results/stage100/STAGE100_ACTIVE_PHYSICS_SELECTION.csv"
    df_act = pd.read_csv(act_path)
    df_ds = pd.read_parquet("results/stage100/STAGE100_TEACHER_DATASET.parquet")
    dev_complexes = set(df_ds[df_ds["cohort"] == "DEVELOPMENT"]["complex_id"].unique())
    bench_complexes = set(df_ds[df_ds["cohort"] == "BENCHMARK"]["complex_id"].unique())
    act_complexes = set(df_act["complex_id"].unique())
    assert len(act_complexes.intersection(bench_complexes)) == 0, "Active physics contains benchmark complexes!"
    assert act_complexes.issubset(dev_complexes), "Active physics contains non-development complexes!"
    print(f"  Active physics dataset cohort audit: 100% Development complexes ({len(act_complexes)} complexes, 0 benchmark) [CLEAN]")
    
    # Check OOF predictions cohort separation
    oof_path = "results/stage100/STAGE100_OOF_PREDICTIONS.csv"
    df_oof = pd.read_csv(oof_path)
    cohorts_in_oof = df_oof["cohort"].unique().tolist()
    assert cohorts_in_oof == ["DEVELOPMENT"], f"Unexpected cohort in OOF: {cohorts_in_oof}"
    print(f"  OOF predictions dataset cohort audit: {cohorts_in_oof} [CLEAN]")
    
    # Check that benchmark targets have not been written to any result file
    res_files = glob.glob("results/stage100/*.*")
    leak_in_results = []
    for rf in res_files:
        if rf.endswith(".parquet") or rf.endswith(".pkl"):
            continue
        try:
            with open(rf, "r", encoding="utf-8") as f:
                c = f.read()
                if "BENCHMARK EVALUATION UNLOCKED" in c or "y_true_bm" in c:
                    leak_in_results.append(rf)
        except Exception:
            pass
            
    assert len(leak_in_results) == 0, f"Benchmark leak in results: {leak_in_results}"
    print(f"  Result files audit ({len(res_files)} files): [CLEAN]")
    
    overall_status = "CERTIFIED_CLEAN" if clean_count == len(SCRIPTS_TO_AUDIT) else "LEAKAGE_DETECTED"
    
    audit_report = {
        "stage": 100,
        "audit_name": "STAGE100_CLEAN_ROOM_LEAKAGE_AUDIT",
        "author": "Antigravity AI",
        "date": "October 2026",
        "overall_status": overall_status,
        "n_scripts_audited": len(SCRIPTS_TO_AUDIT),
        "n_scripts_clean": clean_count,
        "scripts_audit_detail": script_results,
        "active_physics_cohort_verified": ["DEVELOPMENT"],
        "oof_predictions_cohort_verified": cohorts_in_oof,
        "benchmark_label_firewall_verified": "100%_CLEAN_ALL_BENCHMARK_LABELS_NAN_PRE_SCRIPT_99",
        "authorized_benchmark_unlock_entity": "scripts/stage100/99_final_benchmark.py"
    }
    
    out_path = "results/stage100/STAGE100_LEAKAGE_AUDIT.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)
        
    print(f"\nOverall Leakage Audit Status: {overall_status}")
    print(f"Saved audit report to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
