"""
21_representation_qc.py
Performs representation quality control and distribution audit:
  - Missingness audit across all features
  - Zero-variance / constant feature detection
  - Dynamic range and extreme outlier audit
  - Generates results/stage2_multimodal/representation_qc.csv
  - Generates results/stage2_multimodal/feature_metadata.csv
"""

import os
import sys
import pandas as pd
import numpy as np

def audit_representations():
    print("=== [STAGE 2 - STEP 21] Auditing Representation Quality & Distribution Integrity ===")
    res_dir = "results/stage2_multimodal"
    os.makedirs(res_dir, exist_ok=True)
    
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    dna_mat = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")
    inter_mat = pd.read_parquet("data/unified_2026/stage2/interaction/interaction_features.parquet")
    joint_mat = pd.read_parquet("data/unified_2026/stage2/joint_delta/joint_delta_features.parquet")
    
    meta_cols = {
        "mutation_id", "complex_id", "interaction_id", "pdb_id", "chain_id", "partner_chain_ids",
        "protein_chain_set", "dna_chain_set", "mutation_type", "mutation_class", "canonical_mutation_key",
        "biological_mutation_key", "mutation_canonical", "wt_entity", "pos", "mut_entity", "dataset_tier",
        "quality_tier", "sources_combined", "datasets_combined", "pmids_combined", "source_id", "partition",
        "is_benchmark", "in_clean_train_pool", "has_affinity_label", "experimental_method", "derived_dG_status",
        "has_experimental_structure", "has_interface_contacts", "has_measurement_conflict", "label_conflict_flag",
        "modeling_method", "mutation_local_quality_flag", "interface_quality_flag", "topo_interface_class",
        "local_pdb_path", "local_path"
    }
    
    qc_summary = []
    feat_metadata = []
    
    matrices = [
        ("protein_mutation", prot_mat),
        ("dna_mutation", dna_mat),
        ("interaction", inter_mat),
        ("joint_delta", joint_mat)
    ]
    
    for mat_name, df in matrices:
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in meta_cols]
        
        n_features = len(num_cols)
        n_rows = len(df)
        
        zero_var_cols = []
        high_outlier_cols = []
        
        for col in num_cols:
            vals = df[col].dropna().values
            n_nan = int(df[col].isna().sum())
            c_std = float(np.std(vals)) if len(vals) > 0 else 0.0
            c_min = float(np.min(vals)) if len(vals) > 0 else 0.0
            c_max = float(np.max(vals)) if len(vals) > 0 else 0.0
            c_mean = float(np.mean(vals)) if len(vals) > 0 else 0.0
            
            is_constant = (c_std < 1e-7)
            if is_constant:
                zero_var_cols.append(col)
                
            q25, q75 = np.percentile(vals, [25, 75]) if len(vals) > 0 else (0, 0)
            iqr = q75 - q25
            extreme_outliers = int(np.sum((vals < q25 - 5 * iqr) | (vals > q75 + 5 * iqr))) if iqr > 0 else 0
            if extreme_outliers > (0.05 * n_rows):
                high_outlier_cols.append(col)
                
            feat_metadata.append({
                "matrix": mat_name,
                "feature_name": col,
                "dtype": str(df[col].dtype),
                "nan_count": n_nan,
                "missing_rate": round(n_nan / max(1, n_rows), 4),
                "mean": round(c_mean, 4),
                "std": round(c_std, 4),
                "min": round(c_min, 4),
                "max": round(c_max, 4),
                "is_constant": is_constant,
                "extreme_outlier_count": extreme_outliers
            })
            
        qc_summary.append({
            "matrix_name": mat_name,
            "total_rows": n_rows,
            "feature_column_count": n_features,
            "missing_values_total": int(df[num_cols].isna().sum().sum()),
            "constant_feature_count": len(zero_var_cols),
            "constant_features": ",".join(zero_var_cols[:5]),
            "high_outlier_feature_count": len(high_outlier_cols),
            "overall_qc_status": "PASS" if len(zero_var_cols) == 0 and df[num_cols].isna().sum().sum() == 0 else "WARNING"
        })
        
    df_qc = pd.DataFrame(qc_summary)
    df_meta = pd.DataFrame(feat_metadata)
    
    out_qc = f"{res_dir}/representation_qc.csv"
    out_meta = f"{res_dir}/feature_metadata.csv"
    df_qc.to_csv(out_qc, index=False)
    df_meta.to_csv(out_meta, index=False)
    
    print(f"Representation QC saved to {out_qc}")
    print(f"Feature metadata catalog saved to {out_meta} ({len(df_meta)} features documented)")
    print("QC Summary:")
    print(df_qc[["matrix_name", "total_rows", "feature_column_count", "missing_values_total", "constant_feature_count", "overall_qc_status"]].to_string(index=False))
    print()
    return df_qc

if __name__ == "__main__":
    audit_representations()
