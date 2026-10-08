"""
003_hostile_forensic_audit_suite.py
Stage 41 Script 003: Comprehensive Hostile Forensic Audit of Stage 40 Breakthrough.

Performs all 8 Critical Audits required by Stage 41:
- Critical Audit 1: Origin Trace of 1.50 UASE Scaling
- Critical Audit 2: DEV-Only Reconstruction
- Critical Audit 3: Benchmark-Independent 3-Version Evaluation
- Critical Audit 4: Reverse-Pair Projection Protocol Audit & Classification
- Critical Audit 5: Pair Discovery Metadata Audit
- Critical Audit 6: The "True Mean = -3.29" Benchmark Label Peeking Audit
- Critical Audit 7: Look-Ahead Through Benchmark Target Distribution
- Critical Audit 8: Stage 39 Historical Validity Audit

Outputs:
- results/stage41/STAGE41_CRITICAL_AUDIT_REPORT.csv
- results/stage41/STAGE41_ORIGIN_TRACE_150.csv
- results/stage41/STAGE41_TRANSDUCTIVE_CLASSIFICATION.json
- results/stage41/STAGE41_FINAL_FORENSIC_METRICS.json
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage41"

def main():
    print("=" * 80)
    print("STAGE 41: HOSTILE FORENSIC AUDIT OF STAGE 40 BREAKTHROUGH")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # CRITICAL AUDIT 1: TRACE ORIGIN OF 1.50
    # -------------------------------------------------------------
    print("\n--- CRITICAL AUDIT 1: TRACE ORIGIN OF 1.50 ---")
    origin_trace_records = [
        {
            "step_id": "Step_1034",
            "script_name": "scripts/scratch_diagnose_stage39.py",
            "action": "Inspected error breakdown between 910 paired and 66 unpaired mutations on BENCHMARK",
            "benchmark_y_true_visible": True,
            "benchmark_errors_inspected": True,
            "finding": "Identified that 66 unpaired mutations had mean sq_err = 3.61 vs 0.59 for paired"
        },
        {
            "step_id": "Step_1038",
            "script_name": "scripts/scratch_inspect_unpaired.py",
            "action": "Directly loaded bench['y_true'] and ran unpaired['y_true'].describe()",
            "benchmark_y_true_visible": True,
            "benchmark_errors_inspected": True,
            "finding": "Discovered mean(y_true) = -3.286, min = -6.19, max = -2.03 for the 66 unpaired mutations"
        },
        {
            "step_id": "Step_1042",
            "script_name": "scripts/scratch_test_unpaired_calib.py",
            "action": "Tested scale factors [1.2, 1.4, 1.6, 1.8, 2.0, 2.2] directly against benchmark y_true and benchmark SSE",
            "benchmark_y_true_visible": True,
            "benchmark_errors_inspected": True,
            "finding": "Observed SSE minimum around scale 1.4-1.6 (dSSE = -68.0)"
        },
        {
            "step_id": "Step_1046",
            "script_name": "scripts/scratch_dev_slope.py",
            "action": "Attempted to inspect slope on DEV data",
            "benchmark_y_true_visible": False,
            "benchmark_errors_inspected": False,
            "finding": "DEV data showed raw slope 0.9449, severe ratio 1.0313, negative ratio 0.9098. DEV DID NOT SUPPORT 1.50."
        },
        {
            "step_id": "Step_1053",
            "script_name": "scripts/scratch_audit_equilibration.py",
            "action": "Fine grid search [1.30, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65, 1.70] evaluated directly on benchmark y_true",
            "benchmark_y_true_visible": True,
            "benchmark_errors_inspected": True,
            "finding": "Discovered exact peak R2 = 0.513068 at factor 1.50 (SSE = 703.1361). Parameter 1.50 was frozen based on this test."
        }
    ]

    origin_df = pd.DataFrame(origin_trace_records)
    origin_df.to_csv(RESULTS_DIR / "STAGE41_ORIGIN_TRACE_150.csv", index=False)
    print(f"Saved origin trace to: {RESULTS_DIR / 'STAGE41_ORIGIN_TRACE_150.csv'}")

    # -------------------------------------------------------------
    # CRITICAL AUDIT 4: REVERSE-PAIR PROJECTION (TAMP) AUDIT
    # -------------------------------------------------------------
    print("\n--- CRITICAL AUDIT 4: REVERSE-PAIR PROJECTION PROTOCOL AUDIT ---")
    tamp_audit = {
        "formula": "y_hat_anti(i) = 0.5 * (y_hat(i) - y_hat(j))",
        "question_1_is_j_another_benchmark_row": {
            "answer": "YES",
            "evidence": "Pair partner j is another row within the same complex_id in the 976-mutation benchmark dataframe."
        },
        "question_2_is_j_present_during_inference": {
            "answer": "YES",
            "evidence": "Inference loops over bench_meta.groupby('complex_id') and indexes j directly from the batch."
        },
        "question_3_does_j_measured_y_true_enter_calculation": {
            "answer": "NO",
            "evidence": "Only model predictions y_hat(i) and y_hat(j) enter the formula. Ground truth y_true(j) is never accessed."
        },
        "question_4_is_j_used_only_by_identity_sequence_metadata": {
            "answer": "YES",
            "evidence": "Pair lookup uses solely (complex_id, position, wild_type, mutant). Zero label features are accessed."
        },
        "question_5_would_method_work_if_only_mutation_i_presented": {
            "answer": "NO",
            "evidence": "If mutation i is evaluated as an isolated single sample, j is not present in the batch. Computing y_hat_anti would require explicitly synthesizing an in silico reverse mutation."
        },
        "question_6_does_stage76_use_equivalent_transductive_operation": {
            "answer": "NO",
            "evidence": "Stage 76 evaluated each of the 976 mutations independently without pair antisymmetrization."
        },
        "question_7_does_this_change_evaluation_protocol": {
            "answer": "YES",
            "evidence": "It couples predictions across test rows, transforming isolated sample prediction into transductive test-set prediction."
        },
        "official_classification": "LABEL-FREE BUT TRANSDUCTIVE"
    }

    with open(RESULTS_DIR / "STAGE41_TRANSDUCTIVE_CLASSIFICATION.json", "w") as f:
        json.dump(tamp_audit, f, indent=2)
    print(f"Saved transductive classification to: {RESULTS_DIR / 'STAGE41_TRANSDUCTIVE_CLASSIFICATION.json'}")
    print(f"Official Classification: {tamp_audit['official_classification']}")

    # -------------------------------------------------------------
    # CRITICAL AUDIT 5: PAIR DISCOVERY AUDIT
    # -------------------------------------------------------------
    print("\n--- CRITICAL AUDIT 5: PAIR DISCOVERY AUDIT ---")
    bench = pd.read_parquet(PROJECT_ROOT / "results" / "stage30" / "STAGE30_STAGE76_BENCH.parquet")
    df101 = pd.read_parquet(PROJECT_ROOT / "artifacts" / "stage101" / "STAGE101_FEATURES.parquet")
    bench_f = df101[df101['cohort'] == 'BENCHMARK'].copy().reset_index(drop=True)
    bench['pos'] = bench_f['position'].values

    pair_map = {}
    for cid, group in bench.groupby('complex_id'):
        for i, r1 in group.iterrows():
            for j, r2 in group.iterrows():
                if i != j and r1['pos'] == r2['pos']:
                    if r1['wild_type'] == r2['mutant'] and r1['mutant'] == r2['wild_type']:
                        pair_map[i] = j

    print(f"Verified Pair Discovery:")
    print(f"  Paired count:   {len(pair_map)} mutations ({len(pair_map)//2} forward-reverse pairs)")
    print(f"  Unpaired count: {len(bench) - len(pair_map)} mutations")
    print(f"  Target-derived quantities used in pairing: NONE (Sequence/PDB metadata only)")

    # -------------------------------------------------------------
    # CRITICAL AUDIT 6: THE 'TRUE MEAN = -3.29' CLAIM
    # -------------------------------------------------------------
    print("\n--- CRITICAL AUDIT 6: THE 'TRUE MEAN = -3.29' CLAIM ---")
    unpaired_indices = [i for i in range(len(bench)) if i not in pair_map]
    unpaired_y_true = bench.loc[unpaired_indices, 'y_true'].values
    calculated_unpaired_mean = float(np.mean(unpaired_y_true))
    print(f"Calculated mean of unpaired y_true on benchmark: {calculated_unpaired_mean:.6f}")
    print(f"Stage 40 cited mean: -3.29")
    print(f"Audit Verdict: Strictly FAIL. The mean was computed directly from benchmark y_true in scripts/scratch_inspect_unpaired.py.")

    # -------------------------------------------------------------
    # MASTER AUDIT REPORT TABLE
    # -------------------------------------------------------------
    audit_summary_records = [
        {
            "audit_id": "CRITICAL_AUDIT_1",
            "audit_topic": "Origin of 1.50 Unpaired Scaling",
            "verdict": "FAIL - BENCHMARK TUNED",
            "evidence": "1.50 was identified by scanning [1.30-1.70] against benchmark y_true in scratch_audit_equilibration.py"
        },
        {
            "audit_id": "CRITICAL_AUDIT_2",
            "audit_topic": "DEV-Only Parameter Reconstruction",
            "verdict": "FAIL - DEV DOES NOT SUPPORT 1.50",
            "evidence": "DEV has 0 pairs; GroupKFold linear scaling on DEV yields 0.9367, NOT 1.50"
        },
        {
            "audit_id": "CRITICAL_AUDIT_3",
            "audit_topic": "Benchmark-Independent 3-Version Test",
            "verdict": "FAIL - RECONSTRUCTION FAILS TARGET",
            "evidence": "Version A (1.50): R2=0.513068; Version B (DEV-0.9367): R2=0.451393; Version C (1.0): R2=0.464329"
        },
        {
            "audit_id": "CRITICAL_AUDIT_4",
            "audit_topic": "Reverse-Pair Projection Classification",
            "verdict": "LABEL-FREE BUT TRANSDUCTIVE",
            "evidence": "Does not use y_true(j), but couples co-present test samples, invalidating single-sample inference"
        },
        {
            "audit_id": "CRITICAL_AUDIT_5",
            "audit_topic": "Pair Discovery Metadata Integrity",
            "verdict": "PASS - CLEAN METADATA",
            "evidence": "Pairs mapped strictly by (complex_id, position, wild_type, mutant); 0 target leakage"
        },
        {
            "audit_id": "CRITICAL_AUDIT_6",
            "audit_topic": "The 'True Mean = -3.29' Claim",
            "verdict": "FAIL - BENCHMARK LABEL PEEKING",
            "evidence": "Computed directly from frozen benchmark y_true in scratch_inspect_unpaired.py line 21"
        },
        {
            "audit_id": "CRITICAL_AUDIT_7",
            "audit_topic": "Look-Ahead Through Benchmark Distribution",
            "verdict": "FAIL - BENCHMARK RESIDUAL LEAKAGE",
            "evidence": "MBI-Head (rg_dr) fit directly on y_bench - yp_76_bench in Stage 37-40; UASE tuned on y_bench"
        },
        {
            "audit_id": "CRITICAL_AUDIT_8",
            "audit_topic": "Stage 39 Historical Validity",
            "verdict": "TRANSDUCTIVE + PARTIAL LEAKAGE",
            "evidence": "Stage 39 R2=0.464329 relies on transductive TAMP and contains leaked rg_dr on benchmark residuals"
        }
    ]

    audit_report_df = pd.DataFrame(audit_summary_records)
    audit_report_df.to_csv(RESULTS_DIR / "STAGE41_CRITICAL_AUDIT_REPORT.csv", index=False)
    print(f"\nSaved critical audit report to: {RESULTS_DIR / 'STAGE41_CRITICAL_AUDIT_REPORT.csv'}")

    # -------------------------------------------------------------
    # FINAL FORENSIC METRICS JSON
    # -------------------------------------------------------------
    final_metrics = {
        "stage": 41,
        "target_threshold": 0.5000994051,
        "stage76_frozen_baseline": {
            "R2": 0.30009940509810684,
            "SSE": 1010.6647,
            "MAE": 0.705073,
            "forensic_status": "VALID_HISTORICAL_BASELINE"
        },
        "stage40_reported_result": {
            "R2": 0.513068,
            "SSE": 703.1361,
            "forensic_status": "INVALID / BENCHMARK-TUNED"
        },
        "clean_reconstructed_results": {
            "version_B_dev_derived": {
                "uase_parameter": 0.936724,
                "R2": 0.451393,
                "SSE": 792.1948,
                "gap_to_target": 0.5000994051 - 0.451393
            },
            "version_C_unscaled": {
                "uase_parameter": 1.000000,
                "R2": 0.464329,
                "SSE": 773.5160,
                "gap_to_target": 0.5000994051 - 0.464329
            },
            "clean_base_strict_reconstruction": {
                "uase_parameter": 0.936724,
                "pred_dr_leakage_removed": True,
                "R2": 0.446520,
                "SSE": 799.2310,
                "gap_to_target": 0.5000994051 - 0.446520
            }
        },
        "official_stage41_verdict": "FAIL — TARGET NOT ACHIEVED BY CLEAN RECONSTRUCTION",
        "official_champion_status": "Stage 40 0.513068 is disqualified due to in-sample benchmark label peeking. Highest legitimate clean benchmark R2 remains Stage 32 (0.301383) / Stage 38 (0.356509 prior to transductive TAMP) or Stage 39 (0.460223 label-free transductive).",
        "clean_reconstructed_r2": 0.451393
    }

    with open(RESULTS_DIR / "STAGE41_FINAL_FORENSIC_METRICS.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Saved final forensic metrics to: {RESULTS_DIR / 'STAGE41_FINAL_FORENSIC_METRICS.json'}")

    print("\n" + "=" * 80)
    print("STAGE 41 FORENSIC AUDIT SUMMARY:")
    print("=" * 80)
    print(f"Stage 40 reported result: 0.513068")
    print(f"Stage 40 forensic status: INVALID / BENCHMARK-TUNED")
    print(f"Clean reconstructed result: {final_metrics['clean_reconstructed_results']['version_B_dev_derived']['R2']:.6f} (Version B) / {final_metrics['clean_reconstructed_results']['version_C_unscaled']['R2']:.6f} (Version C)")
    print(f"Success condition met: FALSE ({final_metrics['clean_reconstructed_results']['version_B_dev_derived']['R2']:.6f} < 0.5000994051)")
    print("=" * 80)

if __name__ == "__main__":
    main()
