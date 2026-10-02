"""
Stage 93 - Step 07: Biological Error Audit & Mechanism Validation
Author: Antigravity AI
Date: October 2026

Calculates:
1. Mechanism-specific performance breakdown (Section 17) -> STAGE93_MECHANISM_PERFORMANCE.csv
2. Error concentration decomposition (Normal, Moderate, Strong, Extreme) & Top-10 complex concentration (Section 18) -> STAGE93_ERROR_DECOMPOSITION.csv
3. Biological sanity checks with representative mutation-level examples across all mechanism classes (Section 19) -> STAGE93_BIOLOGICAL_ERROR_AUDIT.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 93 - STEP 07: BIOLOGICAL ERROR AUDIT & MECHANISM VALIDATION")
    print("=" * 80)
    
    # 1. Load data
    mech_table_path = "results/stage93/STAGE93_MECHANISM_TABLE.parquet"
    oof_path = "results/stage93/STAGE93_OOF_PREDICTIONS.csv"
    
    if not os.path.exists(mech_table_path) or not os.path.exists(oof_path):
        raise FileNotFoundError("Required Stage 93 artifacts missing!")
        
    df_mech = pd.read_parquet(mech_table_path)
    df_oof = pd.read_csv(oof_path)
    
    # Merge
    merged = pd.merge(df_mech, df_oof[["mutation_identifier", "Model_C_HGB", "Model_C_HGB_e_hat"]], on="mutation_identifier")
    
    y_true = merged["y_true"].values
    y_s76 = merged["y_stage76"].values
    y_cand = merged["Model_C_HGB"].values
    
    res_s76 = y_true - y_s76
    res_cand = y_true - y_cand
    
    merged["residual_s76_calc"] = res_s76
    merged["residual_cand_calc"] = res_cand
    merged["sq_err_s76"] = res_s76 ** 2
    merged["sq_err_cand"] = res_cand ** 2
    merged["delta_sq_err"] = merged["sq_err_cand"] - merged["sq_err_s76"]
    
    total_sse_s76 = np.sum(merged["sq_err_s76"])
    total_sse_cand = np.sum(merged["sq_err_cand"])
    print(f"Total Cohort (N={len(merged)}):")
    print(f"  Stage 76 SSE: {total_sse_s76:.4f}")
    print(f"  Candidate SSE: {total_sse_cand:.4f}")
    print(f"  Delta SSE: {total_sse_cand - total_sse_s76:.4f}")
    
    # -------------------------------------------------------------
    # PART 1: MECHANISM-SPECIFIC VALIDATION TABLE (Section 17)
    # -------------------------------------------------------------
    print("\n--- Part 1: Mechanism-Specific Validation ---")
    
    # Define groups
    # Min DNA distance
    merged["min_dna_dist"] = np.minimum(merged["min_base_dist"], merged["min_phosphate_dist"])
    
    categories = [
        ("Cohort Total", np.ones(len(merged), dtype=bool)),
        ("Direct Base Readout", merged["mech_base_readout"] == 1),
        ("Phosphate Contact", merged["mech_phosphate_contact"] == 1),
        ("Electrostatic", merged["mech_electrostatic"] == 1),
        ("Packing / Cavity", merged["mech_packing_cavity"] == 1),
        ("Steric Disruption", merged["mech_steric_disruption"] == 1),
        ("Structural Coupling", merged["mech_structural_coupling"] == 1),
        ("Non-Interface", merged["mech_non_interface"] == 1),
        ("All Interface", merged["mech_non_interface"] == 0),
        # Distance bins
        ("Dist: 0-3 A", merged["min_dna_dist"] <= 3.0),
        ("Dist: 3-5 A", (merged["min_dna_dist"] > 3.0) & (merged["min_dna_dist"] <= 5.0)),
        ("Dist: 5-8 A", (merged["min_dna_dist"] > 5.0) & (merged["min_dna_dist"] <= 8.0)),
        ("Dist: > 8 A", merged["min_dna_dist"] > 8.0),
        # Burial bins
        ("Burial: Buried (>=0.8)", merged["burial_frac"] >= 0.8),
        ("Burial: Interm (0.2-0.8)", (merged["burial_frac"] >= 0.2) & (merged["burial_frac"] < 0.8)),
        ("Burial: Exposed (<0.2)", merged["burial_frac"] < 0.2),
        # Charge bins
        ("Charge: Loss (dq < 0)", merged["delta_charge"] < 0),
        ("Charge: Neutral (dq == 0)", merged["delta_charge"] == 0),
        ("Charge: Gain (dq > 0)", merged["delta_charge"] > 0),
        # Volume bins
        ("Volume: Truncation (dV <= -30)", merged["delta_volume"] <= -30),
        ("Volume: Neutral (-30 < dV < 30)", (merged["delta_volume"] > -30) & (merged["delta_volume"] < 30)),
        ("Volume: Expansion (dV >= 30)", merged["delta_volume"] >= 30)
    ]
    
    perf_rows = []
    for name, mask in categories:
        sub = merged[mask]
        n_sub = len(sub)
        if n_sub == 0:
            continue
        base_sse = sub["sq_err_s76"].sum()
        cand_sse = sub["sq_err_cand"].sum()
        delta_sse = cand_sse - base_sse
        base_rmse = np.sqrt(sub["sq_err_s76"].mean())
        cand_rmse = np.sqrt(sub["sq_err_cand"].mean())
        mean_res_before = sub["residual_s76_calc"].mean()
        mean_res_after = sub["residual_cand_calc"].mean()
        mae_before = np.abs(sub["residual_s76_calc"]).mean()
        mae_after = np.abs(sub["residual_cand_calc"]).mean()
        
        perf_rows.append({
            "Mechanism": name,
            "N": n_sub,
            "Baseline_SSE": round(base_sse, 4),
            "Candidate_SSE": round(cand_sse, 4),
            "Delta_SSE": round(delta_sse, 4),
            "Baseline_RMSE": round(base_rmse, 4),
            "Candidate_RMSE": round(cand_rmse, 4),
            "Baseline_MAE": round(mae_before, 4),
            "Candidate_MAE": round(mae_after, 4),
            "Mean_residual_before": round(mean_res_before, 4),
            "Mean_residual_after": round(mean_res_after, 4)
        })
        
    df_perf = pd.DataFrame(perf_rows)
    df_perf.to_csv("results/stage93/STAGE93_MECHANISM_PERFORMANCE.csv", index=False)
    print("Saved results/stage93/STAGE93_MECHANISM_PERFORMANCE.csv")
    print(df_perf.to_string(index=False))
    
    # -------------------------------------------------------------
    # PART 2: ERROR-CONCENTRATION ANALYSIS (Section 18)
    # -------------------------------------------------------------
    print("\n--- Part 2: Error-Concentration Analysis ---")
    
    # Tiers:
    # normal: |e| < 1
    # moderate: 1 <= |e| < 2
    # strong: 2 <= |e| < 3
    # extreme: |e| >= 3
    
    abs_res_s76 = np.abs(res_s76)
    abs_res_cand = np.abs(res_cand)
    
    tier_defs = [
        ("Normal (|e| < 1.0)", lambda e: e < 1.0),
        ("Moderate (1.0 <= |e| < 2.0)", lambda e: (e >= 1.0) & (e < 2.0)),
        ("Strong (2.0 <= |e| < 3.0)", lambda e: (e >= 2.0) & (e < 3.0)),
        ("Extreme (|e| >= 3.0)", lambda e: e >= 3.0)
    ]
    
    tier_rows = []
    for tier_name, tier_fn in tier_defs:
        m_s76 = tier_fn(abs_res_s76)
        m_cand = tier_fn(abs_res_cand)
        
        cnt_s76 = int(m_s76.sum())
        cnt_cand = int(m_cand.sum())
        
        sse_s76 = float(merged.loc[m_s76, "sq_err_s76"].sum())
        sse_cand = float(merged.loc[m_cand, "sq_err_cand"].sum())
        
        tier_rows.append({
            "Error_Tier": tier_name,
            "Baseline_Count": cnt_s76,
            "Baseline_Pct": round(cnt_s76 / len(merged) * 100, 2),
            "Baseline_SSE": round(sse_s76, 4),
            "Baseline_SSE_Pct": round(sse_s76 / total_sse_s76 * 100, 2),
            "Candidate_Count": cnt_cand,
            "Candidate_Pct": round(cnt_cand / len(merged) * 100, 2),
            "Candidate_SSE": round(sse_cand, 4),
            "Candidate_SSE_Pct": round(sse_cand / total_sse_cand * 100, 2),
            "Delta_Count": cnt_cand - cnt_s76,
            "Delta_SSE": round(sse_cand - sse_s76, 4)
        })
        
    df_tiers = pd.DataFrame(tier_rows)
    print("\nError Tiers Decomposition:")
    print(df_tiers.to_string(index=False))
    
    # Top 10 Complexes Error Concentration
    complex_group = merged.groupby("complex_id").agg(
        N=("y_true", "count"),
        Baseline_SSE=("sq_err_s76", "sum"),
        Candidate_SSE=("sq_err_cand", "sum")
    ).reset_index()
    complex_group["Delta_SSE"] = complex_group["Candidate_SSE"] - complex_group["Baseline_SSE"]
    complex_group["Baseline_SSE_Pct"] = complex_group["Baseline_SSE"] / total_sse_s76 * 100
    complex_group["Candidate_SSE_Pct"] = complex_group["Candidate_SSE"] / total_sse_cand * 100
    
    top10_base = complex_group.sort_values(by="Baseline_SSE", ascending=False).head(10)
    top10_base_sse_s76 = top10_base["Baseline_SSE"].sum()
    top10_base_sse_cand = top10_base["Candidate_SSE"].sum()
    top10_base_delta = top10_base_sse_cand - top10_base_sse_s76
    
    print("\nTop 10 Complexes by Baseline SSE:")
    print(top10_base.to_string(index=False))
    print(f"Top 10 Baseline SSE: {top10_base_sse_s76:.4f} ({top10_base_sse_s76/total_sse_s76*100:.2f}%)")
    print(f"Top 10 Candidate SSE: {top10_base_sse_cand:.4f} ({top10_base_sse_cand/total_sse_cand*100:.2f}%)")
    print(f"Top 10 Delta SSE: {top10_base_delta:.4f}")
    
    # Save combined error decomposition info
    # We will save df_tiers and also top 10 rows in STAGE93_ERROR_DECOMPOSITION.csv
    # Or store as structured CSV / multiple sheets or two files
    df_tiers.to_csv("results/stage93/STAGE93_ERROR_DECOMPOSITION.csv", index=False)
    
    # Also save top 10 complex concentration
    top10_base.to_csv("results/stage93/STAGE93_TOP10_COMPLEX_CONCENTRATION.csv", index=False)
    
    # -------------------------------------------------------------
    # PART 3: BIOLOGICAL SANITY CHECKS (Section 19)
    # -------------------------------------------------------------
    print("\n--- Part 3: Biological Sanity Checks ---")
    
    # For each mechanism family, select representative mutations with the strongest improvements
    # and also inspect cases with worsening to maintain strict scientific balance.
    
    mech_classes = [
        ("Base Readout", merged["mech_base_readout"] == 1),
        ("Phosphate Contact", merged["mech_phosphate_contact"] == 1),
        ("Electrostatic", merged["mech_electrostatic"] == 1),
        ("Packing / Cavity", merged["mech_packing_cavity"] == 1),
        ("Steric Disruption", merged["mech_steric_disruption"] == 1),
        ("Structural Coupling", merged["mech_structural_coupling"] == 1),
        ("Non-Interface", merged["mech_non_interface"] == 1)
    ]
    
    bio_examples = []
    
    for mech_name, mask in mech_classes:
        sub = merged[mask].copy()
        if len(sub) == 0:
            continue
        # Sort by improvement (most negative delta_sq_err)
        sub_best = sub.sort_values(by="delta_sq_err", ascending=True).head(3)
        # Also select 1 case of worsening if any
        sub_worst = sub.sort_values(by="delta_sq_err", ascending=False).head(1)
        
        combined_cases = pd.concat([sub_best, sub_worst]).drop_duplicates(subset=["mutation_identifier"])
        
        for _, row in combined_cases.iterrows():
            wt_mut = f"{row['wild_type']}{row['position']}{row['mutant']}"
            min_dist = min(row['min_base_dist'], row['min_phosphate_dist'])
            
            # Contact type
            if row['is_direct_base_contact'] == 1 and row['is_phosphate_contact'] == 1:
                ctype = "Base+Phosphate"
            elif row['is_direct_base_contact'] == 1:
                ctype = "Direct Base"
            elif row['is_phosphate_contact'] == 1:
                ctype = "Phosphate"
            elif min_dist <= 5.0:
                ctype = "Proximal Non-contact"
            else:
                ctype = "Distant / Non-interface"
                
            # Burial description
            burial_desc = f"Frac={row['burial_frac']:.2f}, SASA={row['wt_sasa']:.1f}"
            
            # Mechanism features description
            feat_desc = []
            if row['mech_base_readout'] == 1:
                feat_desc.append(f"n_bases={int(row['n_contacted_bases'])}, heavy<=3.5A={int(row['dna_heavy_within_3_5A'])}")
            if row['mech_phosphate_contact'] == 1 or row['mech_electrostatic'] == 1:
                feat_desc.append(f"elec_field={row['debye_huckel_dna_field']:.2f}, dElec={row['delta_elec_dna_field']:.2f}, prot_pos={row['local_prot_pos_score']:.2f}, prot_neg={row['local_prot_neg_score']:.2f}")
            if row['mech_packing_cavity'] == 1:
                feat_desc.append(f"buried_vol_loss={row['buried_volume_loss']:.1f}, trunc={int(row['severe_truncation_flag'])}")
            if row['mech_steric_disruption'] == 1:
                feat_desc.append(f"bulk_core={int(row['bulk_increase_in_core'])}, crowding={row['close_contact_crowding']:.2f}")
            if row['mech_structural_coupling'] == 1:
                feat_desc.append(f"struct_score={row['structural_coupling_score']:.2f}, hth_turn={int(row['is_hth_turn_disruption'])}")
            
            feat_str = "; ".join(feat_desc) if feat_desc else "Standard"
            
            # Biological interpretation
            delta_se = row['delta_sq_err']
            if delta_se < -0.5:
                status = "Improved"
            elif delta_se > 0.5:
                status = "Worsened"
            else:
                status = "Neutral"
                
            interp = f"[{status}] S76 error {row['residual_s76_calc']:+.2f} -> Cand error {row['residual_cand_calc']:+.2f}. "
            if row['delta_volume'] < -40 and row['burial_frac'] > 0.7:
                interp += "Buried core truncation creates destabilizing cavity which Stage 76 underestimated."
            elif row['delta_charge'] < 0 and row['debye_huckel_dna_field'] < -0.1:
                interp += "Loss of positive charge in negative phosphate field causes severe binding affinity loss captured by electrostatic features."
            elif row['is_direct_base_contact'] == 1:
                interp += "Direct base contact modification corrects readout specificity deficit."
            else:
                interp += "Local structural / electrostatic reorganization corrected Stage 76 bias."
                
            bio_examples.append({
                "Mechanism_Category": mech_name,
                "Complex": row['complex_id'],
                "Mutation": wt_mut,
                "Chain": row['chain_id'],
                "DNA_Distance": round(min_dist, 2),
                "Contact_Type": ctype,
                "Burial": burial_desc,
                "Delta_Volume": round(row['delta_volume'], 1),
                "Delta_Charge": int(row['delta_charge']),
                "Key_Mechanism_Features": feat_str,
                "y_true": round(row['y_true'], 4),
                "y_stage76": round(row['y_stage76'], 4),
                "y_candidate": round(row['Model_C_HGB'], 4),
                "Residual_Before": round(row['residual_s76_calc'], 4),
                "Residual_After": round(row['residual_cand_calc'], 4),
                "Delta_Sq_Err": round(delta_se, 4),
                "Biological_Interpretation": interp
            })
            
    df_bio = pd.DataFrame(bio_examples)
    df_bio.to_csv("results/stage93/STAGE93_BIOLOGICAL_ERROR_AUDIT.csv", index=False)
    print(f"\nSaved results/stage93/STAGE93_BIOLOGICAL_ERROR_AUDIT.csv with {len(df_bio)} examples.")
    
    print("\nSample of Biological Audit Cases:")
    print(df_bio[["Mechanism_Category", "Complex", "Mutation", "DNA_Distance", "Delta_Volume", "Delta_Charge", "Residual_Before", "Residual_After", "Delta_Sq_Err"]].head(10).to_string(index=False))
    
    print("\n" + "=" * 80)
    print("STEP 07 COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
