"""
18_uncertainty_features.py
Computes experimental uncertainty weights and flags:
  - Observation count weighting: weight = sqrt(N_obs) / (1.0 + normalized_ddg_std)
  - Conflict indicator for the 212 high-conflict mutations
  - Measurement temperature and pH deviations from standard (298K, pH 7.0)
  - Dataset tier reliability weighting (Tier A=1.0, Tier B=0.85, Tier C=0.75, Tier D=0.60)
  - Saves to data/unified_2026/stage2/manifests/experimental_uncertainty_weights.parquet & .csv
"""

import os
import sys
import numpy as np
import pandas as pd

def compute_uncertainty_weights():
    print("=== [STAGE 2 - STEP 18] Computing Experimental Uncertainty Weights & Variance Flags ===")
    out_dir = "data/unified_2026/stage2/manifests"
    os.makedirs(out_dir, exist_ok=True)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    
    records = []
    
    # 1. Clean pool mutations (1,300)
    for idx, row in clean_pool.iterrows():
        mid = row["mutation_id"]
        n_obs = int(row.get("num_observations", row.get("observation_count", 1)))
        conflict_val = row.get("label_conflict_flag", None)
        if conflict_val is not None and str(conflict_val).lower() not in ["", "none", "nan", "false"]:
            has_conflict = str(conflict_val).lower() in ["high", "moderate"]
        else:
            has_conflict = bool(row.get("has_measurement_conflict", False))
        ddg_std = float(row.get("normalized_ddg_std", 0.0) or 0.0)
        tier = str(row.get("dataset_tier", "Tier A"))
        
        tier_weight = 1.0 if "Tier A" in tier else 0.85 if "Tier B" in tier else 0.75
        
        # Uncertainty weight: higher observations increase confidence, higher std lowers confidence
        # Downweight high conflict mutations by 50%
        base_w = np.sqrt(max(1, n_obs)) / (1.0 + ddg_std)
        if has_conflict:
            base_w *= 0.5
        weight = float(np.clip(base_w * tier_weight, 0.1, 5.0))
        
        temp_k = float(row.get("temperature_k", 298.15) or 298.15)
        temp_deviation = abs(temp_k - 298.15)
        
        ph = float(row.get("ph", 7.0) or 7.0)
        ph_deviation = abs(ph - 7.0)
        
        records.append({
            "mutation_id": mid,
            "pdb_id": str(row["pdb_id"]).upper(),
            "partition": "TRAIN_CLEAN_POOL",
            "num_observations": n_obs,
            "has_measurement_conflict": has_conflict,
            "normalized_ddg_std": ddg_std,
            "quality_tier": tier,
            "tier_weight": tier_weight,
            "sample_weight": round(weight, 4),
            "temp_deviation_K": round(temp_deviation, 2),
            "ph_deviation": round(ph_deviation, 2),
            "is_high_confidence": 1 if (weight >= 1.0 and not has_conflict) else 0
        })
        
    # 2. Benchmark mutations (976)
    for idx, row in bench_df.iterrows():
        p = row["PDB"].strip().upper()
        ch = row["Dataset_Chain"].strip()
        wt = row["Dataset_WT"].strip()
        pos = int(row["Position"])
        mut = row["Dataset_Mutant"].strip()
        mid = f"BENCH_{p}_{ch}_{wt}{pos}{mut}"
        
        records.append({
            "mutation_id": mid,
            "pdb_id": p,
            "partition": "TEST_BENCHMARK",
            "num_observations": 1,
            "has_measurement_conflict": False,
            "normalized_ddg_std": 0.0,
            "quality_tier": "Benchmark_Frozen",
            "tier_weight": 1.0,
            "sample_weight": 1.0,
            "temp_deviation_K": 0.0,
            "ph_deviation": 0.0,
            "is_high_confidence": 1
        })
        
    df_weights = pd.DataFrame(records)
    out_parquet = f"{out_dir}/experimental_uncertainty_weights.parquet"
    out_csv = f"{out_dir}/experimental_uncertainty_weights.csv"
    df_weights.to_parquet(out_parquet, index=False)
    df_weights.to_csv(out_csv, index=False)
    
    print(f"Saved experimental uncertainty weights to {out_parquet} ({len(df_weights)} rows)")
    print(f"  - High-conflict mutations downweighted: {(df_weights['has_measurement_conflict'] == True).sum()}")
    print(f"  - High confidence samples: {df_weights['is_high_confidence'].sum()}\n")
    return df_weights

if __name__ == "__main__":
    compute_uncertainty_weights()
