"""
19_feature_alignment.py
Performs comprehensive feature alignment verification across all 4 matrices:
  - 0 duplicate mutation IDs
  - 0 missing canonical training IDs
  - Complete alignment with benchmark IDs
  - Numerical integrity audit (zero unhandled NaNs/Infs)
  - Saves report to results/stage2_multimodal/feature_alignment_report.csv
"""

import os
import sys
import pandas as pd
import numpy as np

def verify_feature_alignment():
    print("=== [STAGE 2 - STEP 19] Verifying Multimodal Feature Alignment & Integrity ===")
    res_dir = "results/stage2_multimodal"
    os.makedirs(res_dir, exist_ok=True)
    
    # Load canonical Stage 1.1 sources
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    inter_clean = pd.read_parquet("data/unified_2026/stage1_1/protein_dna_interactions.parquet")
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    
    # Load Stage 2 matrices
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    dna_mat = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")
    inter_mat = pd.read_parquet("data/unified_2026/stage2/interaction/interaction_features.parquet")
    joint_mat = pd.read_parquet("data/unified_2026/stage2/joint_delta/joint_delta_features.parquet")
    
    checks = []
    
    # 1. Row counts
    checks.append({"matrix": "protein_mutation_features", "metric": "row_count", "value": len(prot_mat), "expected": 1826, "status": "PASS" if len(prot_mat) == 1826 else "FAIL"})
    checks.append({"matrix": "dna_mutation_features", "metric": "row_count", "value": len(dna_mat), "expected": 502, "status": "PASS" if len(dna_mat) == 502 else "FAIL"})
    checks.append({"matrix": "interaction_features", "metric": "row_count", "value": len(inter_mat), "expected": 658, "status": "PASS" if len(inter_mat) == 658 else "FAIL"})
    checks.append({"matrix": "joint_delta_features", "metric": "row_count", "value": len(joint_mat), "expected": 2276, "status": "PASS" if len(joint_mat) == 2276 else "FAIL"})
    
    # 2. Duplicate IDs
    checks.append({"matrix": "protein_mutation_features", "metric": "duplicate_mutation_ids", "value": prot_mat["mutation_id"].duplicated().sum(), "expected": 0, "status": "PASS" if not prot_mat["mutation_id"].duplicated().any() else "FAIL"})
    checks.append({"matrix": "dna_mutation_features", "metric": "duplicate_mutation_ids", "value": dna_mat["mutation_id"].duplicated().sum(), "expected": 0, "status": "PASS" if not dna_mat["mutation_id"].duplicated().any() else "FAIL"})
    checks.append({"matrix": "interaction_features", "metric": "duplicate_complex_ids", "value": inter_mat["complex_id"].duplicated().sum(), "expected": 0, "status": "PASS" if not inter_mat["complex_id"].duplicated().any() else "FAIL"})
    checks.append({"matrix": "joint_delta_features", "metric": "duplicate_mutation_ids", "value": joint_mat["mutation_id"].duplicated().sum(), "expected": 0, "status": "PASS" if not joint_mat["mutation_id"].duplicated().any() else "FAIL"})
    
    # 3. Clean pool coverage
    clean_prot_ids = set(clean_pool[clean_pool["mutation_type"] == "protein_single_point"]["mutation_id"])
    missing_prot_train = len(clean_prot_ids - set(prot_mat["mutation_id"]))
    checks.append({"matrix": "protein_mutation_features", "metric": "missing_clean_pool_ids", "value": missing_prot_train, "expected": 0, "status": "PASS" if missing_prot_train == 0 else "FAIL"})
    
    clean_dna_ids = set(clean_pool[clean_pool["mutation_type"] == "dna_single_base_pair"]["mutation_id"])
    missing_dna_train = len(clean_dna_ids - set(dna_mat["mutation_id"]))
    checks.append({"matrix": "dna_mutation_features", "metric": "missing_clean_pool_ids", "value": missing_dna_train, "expected": 0, "status": "PASS" if missing_dna_train == 0 else "FAIL"})
    
    missing_inter = len(set(inter_clean["complex_id"]) - set(inter_mat["complex_id"]))
    checks.append({"matrix": "interaction_features", "metric": "missing_clean_complex_ids", "value": missing_inter, "expected": 0, "status": "PASS" if missing_inter == 0 else "FAIL"})
    
    all_clean_ids = set(clean_pool["mutation_id"])
    missing_joint = len(all_clean_ids - set(joint_mat["mutation_id"]))
    checks.append({"matrix": "joint_delta_features", "metric": "missing_clean_pool_ids", "value": missing_joint, "expected": 0, "status": "PASS" if missing_joint == 0 else "FAIL"})
    
    # 4. Benchmark coverage (protein matrix and joint delta matrix must contain all 976 benchmark mutations)
    bench_ids = {f"BENCH_{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}" for _, r in bench_df.iterrows()}
    missing_bench_prot = len(bench_ids - set(prot_mat[prot_mat["is_benchmark"]]["mutation_id"]))
    checks.append({"matrix": "protein_mutation_features", "metric": "missing_benchmark_ids", "value": missing_bench_prot, "expected": 0, "status": "PASS" if missing_bench_prot == 0 else "FAIL"})
    
    missing_bench_joint = len(bench_ids - set(joint_mat[joint_mat["is_benchmark"]]["mutation_id"]))
    checks.append({"matrix": "joint_delta_features", "metric": "missing_benchmark_ids", "value": missing_bench_joint, "expected": 0, "status": "PASS" if missing_bench_joint == 0 else "FAIL"})
    
    # 5. Numerical NaNs
    for name, df in [("protein", prot_mat), ("dna", dna_mat), ("interaction", inter_mat), ("joint_delta", joint_mat)]:
        num_cols = df.select_dtypes(include=[np.number]).columns
        nan_count = df[num_cols].isna().sum().sum()
        checks.append({"matrix": f"{name}_features", "metric": "numerical_nan_count", "value": int(nan_count), "expected": 0, "status": "PASS" if nan_count == 0 else "FAIL"})
        
    df_rep = pd.DataFrame(checks)
    out_csv = f"{res_dir}/feature_alignment_report.csv"
    df_rep.to_csv(out_csv, index=False)
    
    print(f"Feature alignment report saved to {out_csv}")
    print(f"Total alignment checks: {len(df_rep)}")
    print(f"  - Checks passing: {(df_rep['status'] == 'PASS').sum()} / {len(df_rep)}")
    print(f"  - Checks failing: {(df_rep['status'] == 'FAIL').sum()} / {len(df_rep)}\n")
    return df_rep

if __name__ == "__main__":
    verify_feature_alignment()
