#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 17: BIOLOGICAL CASE STUDIES & PHENOTYPE INTERPRETATION
Author: Antigravity AI
Date: October 2026

Mission:
Automatically select and analyze 4 key cohorts of 10 mutations each (N = 40 total):
  1. 10 Largest Positive Corrections (Delta y = y_stage99 - y_stage98 > 0)
  2. 10 Largest Negative Corrections (Delta y = y_stage99 - y_stage98 < 0)
  3. 10 Largest SSE Improvements (SSE_98 - SSE_99 > 0)
  4. 10 Largest SSE Regressions (SSE_98 - SSE_99 < 0)
  - Detail:
      * PDB ID, mutation identifier, complex ID
      * True ddG (development only)
      * Stage 98 and Stage 99 predictions
      * Physical ensemble shifts: population mean shift, variance shift, hydration change,
        DNA flexibility change, allosteric propagation, and ensemble quality Q_score.
      * Final transport correction.

Output:
  - results/stage99/STAGE99_BIOLOGICAL_CASES.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 17: BIOLOGICAL CASE STUDIES")
    print("=" * 80)
    
    oof_path = "results/stage99/STAGE99_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df_oof = pd.read_csv(oof_path)
    
    y_true = df_oof["y_true"].values
    y_s98 = df_oof["y_stage98"].values
    y_s99 = df_oof["y_stage99"].values
    
    corr = y_s99 - y_s98
    sse_98 = (y_true - y_s98) ** 2
    sse_99 = (y_true - y_s99) ** 2
    improvement = sse_98 - sse_99
    
    df_oof["final_correction"] = corr
    df_oof["sse_98"] = sse_98
    df_oof["sse_99"] = sse_99
    df_oof["sse_improvement"] = improvement
    
    # 1. 10 Largest Positive Corrections
    idx_top_pos = np.argsort(corr)[-10:][::-1]
    # 2. 10 Largest Negative Corrections
    idx_top_neg = np.argsort(corr)[:10]
    # 3. 10 Largest SSE Improvements
    idx_top_imp = np.argsort(improvement)[-10:][::-1]
    # 4. 10 Largest SSE Regressions
    idx_top_reg = np.argsort(improvement)[:10]
    
    case_groups = [
        ("Largest Positive Correction", idx_top_pos),
        ("Largest Negative Correction", idx_top_neg),
        ("Largest SSE Improvement", idx_top_imp),
        ("Largest SSE Regression", idx_top_reg)
    ]
    
    records = []
    
    for cat_name, idx_list in case_groups:
        for idx in idx_list:
            row = df_oof.iloc[idx]
            
            # Extract key physical ensemble descriptors
            mean_shift = row.get("trans_delta_pop_mean_base_dist", 0.0)
            var_shift = row.get("trans_delta_pop_var_base_dist", 0.0)
            hyd_change = row.get("trans_delta_ens_water_mean", 0.0)
            dna_flex = row.get("trans_delta_dna_ens_var_groove", 0.0)
            allo_prop = row.get("trans_delta_allosteric_ens_mean_impact", 0.0)
            q_conf = row.get("ctx_qc_q_ensemble", 0.5)
            
            records.append({
                "Category": cat_name,
                "mutation_identifier": row["mutation_identifier"],
                "pdb_id": row["pdb_id"],
                "complex_id": row["complex_id"],
                "wild_type": row["wild_type"],
                "mutant": row["mutant"],
                "position": row["position"],
                "true_ddg": float(row["y_true"]),
                "stage98_pred": float(row["y_stage98"]),
                "stage99_pred": float(row["y_stage99"]),
                "final_correction": float(row["final_correction"]),
                "sse_improvement": float(row["sse_improvement"]),
                "pop_mean_shift": float(mean_shift),
                "pop_var_shift": float(var_shift),
                "hydration_change": float(hyd_change),
                "dna_flex_change": float(dna_flex),
                "allosteric_prop": float(allo_prop),
                "q_confidence": float(q_conf)
            })
            
    df_cases = pd.DataFrame(records)
    out_path = "results/stage99/STAGE99_BIOLOGICAL_CASES.csv"
    df_cases.to_csv(out_path, index=False)
    
    print(f"Generated {len(df_cases)} biological case studies across 4 categories.")
    print(f"Saved to {out_path}")
    
    print("\nSample Case Study: Top 3 SSE Improvements:")
    top_3 = df_cases[df_cases["Category"] == "Largest SSE Improvement"].head(3)
    for _, r in top_3.iterrows():
        print(f"  - Complex {r['complex_id']} (PDB {r['pdb_id']}), {r['wild_type']}{r['position']}{r['mutant']}: True={r['true_ddg']:.2f}, S98={r['stage98_pred']:.2f}, S99={r['stage99_pred']:.2f} (Corr: {r['final_correction']:+.3f}, dSSE: {r['sse_improvement']:+.4f})")
    print("=" * 80)

if __name__ == "__main__":
    main()
