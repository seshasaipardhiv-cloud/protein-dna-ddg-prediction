"""
Stage 94 - Script 13: Granular Error Decomposition & Mechanism Performance
Author: Antigravity AI
Date: October 2026

Generates:
1. STAGE94_ERROR_DECOMPOSITION.csv (by residual tier: <1, 1-2, 2-3, >=3, and mutation type)
2. STAGE94_MECHANISM_PERFORMANCE.csv (by mechanism, DNA interaction type, burial)
3. STAGE94_COMPLEX_PERFORMANCE.csv (by complex wins, losses, ties, delta SSE)
"""

import os
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 13: GRANULAR ERROR DECOMPOSITION")
    print("=" * 80)
    
    oof_df = pd.read_csv("results/stage94/STAGE94_OOF_PREDICTIONS.csv")
    mech_df = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    
    merged = pd.merge(oof_df, mech_df.drop(columns=["y_true", "y_stage76", "residual_s76"], errors="ignore"), on=["mutation_identifier", "complex_id"])
    
    y_true = merged["y_true"].values
    y_s76 = merged["y_stage76"].values
    y_s94 = merged["y_stage94"].values
    
    res_s76 = y_true - y_s76
    res_s94 = y_true - y_s94
    merged["sq_err_s76"] = res_s76 ** 2
    merged["sq_err_s94"] = res_s94 ** 2
    merged["delta_sq_err"] = merged["sq_err_s94"] - merged["sq_err_s76"]
    
    total_sse_76 = float(np.sum(merged["sq_err_s76"]))
    total_sse_94 = float(np.sum(merged["sq_err_s94"]))
    
    # -------------------------------------------------------------
    # 1. ERROR DECOMPOSITION BY RESIDUAL TIER
    # -------------------------------------------------------------
    abs_res_76 = np.abs(res_s76)
    abs_res_94 = np.abs(res_s94)
    
    tier_defs = [
        ("Normal (|e| < 1.0)", lambda e: e < 1.0),
        ("Moderate (1.0 <= |e| < 2.0)", lambda e: (e >= 1.0) & (e < 2.0)),
        ("Strong (2.0 <= |e| < 3.0)", lambda e: (e >= 2.0) & (e < 3.0)),
        ("Extreme (|e| >= 3.0)", lambda e: e >= 3.0)
    ]
    
    tier_rows = []
    for t_name, t_fn in tier_defs:
        m76 = t_fn(abs_res_76)
        m94 = t_fn(abs_res_94)
        
        c76 = int(np.sum(m76))
        c94 = int(np.sum(m94))
        sse76 = float(merged.loc[m76, "sq_err_s76"].sum())
        sse94 = float(merged.loc[m94, "sq_err_s94"].sum())
        
        tier_rows.append({
            "Error_Tier": t_name,
            "Baseline_Count": c76,
            "Baseline_Pct": round(c76 / len(merged) * 100, 2),
            "Baseline_SSE": round(sse76, 4),
            "Baseline_SSE_Pct": round(sse76 / total_sse_76 * 100, 2),
            "Stage94_Count": c94,
            "Stage94_Pct": round(c94 / len(merged) * 100, 2),
            "Stage94_SSE": round(sse94, 4),
            "Stage94_SSE_Pct": round(sse94 / total_sse_94 * 100, 2),
            "Delta_Count": c94 - c76,
            "Delta_SSE": round(sse94 - sse76, 4)
        })
        
    df_tiers = pd.DataFrame(tier_rows)
    df_tiers.to_csv("results/stage94/STAGE94_ERROR_DECOMPOSITION.csv", index=False)
    print("Error Tier Decomposition:")
    print(df_tiers.to_string(index=False))
    
    # -------------------------------------------------------------
    # 2. MECHANISM PERFORMANCE BREAKDOWN
    # -------------------------------------------------------------
    min_dna = np.minimum(merged["min_base_dist"], merged["min_phosphate_dist"])
    
    categories = [
        ("Overall Cohort", np.ones(len(merged), dtype=bool)),
        ("Direct Base Readout", merged["mech_base_readout"] == 1),
        ("Phosphate Contact", merged["mech_phosphate_contact"] == 1),
        ("Electrostatic Perturbation", merged["mech_electrostatic"] == 1),
        ("Packing / Cavity Creation", merged["mech_packing_cavity"] == 1),
        ("Steric Disruption", merged["mech_steric_disruption"] == 1),
        ("Structural Coupling", merged["mech_structural_coupling"] == 1),
        ("Non-Interface", merged["mech_non_interface"] == 1),
        ("All Interface", merged["mech_non_interface"] == 0),
        # DNA Interaction Types
        ("DNA Type: Direct Base", merged["is_direct_base_contact"] == 1),
        ("DNA Type: Phosphate", merged["is_phosphate_contact"] == 1),
        ("DNA Type: Base + Phosphate", merged["is_mixed_contact"] == 1),
        ("DNA Type: Proximal (<5A non-contact)", (min_dna <= 5.0) & (merged["is_direct_base_contact"] == 0) & (merged["is_phosphate_contact"] == 0)),
        ("DNA Type: Non-contact (>5A)", min_dna > 5.0),
        # Mutation Types
        ("Mut: Charged -> Neutral", (merged["delta_charge"] < 0) & (merged["wild_type"].isin(["R", "K", "H"])) & (merged["mutant"].isin(["A", "G", "V", "L", "I", "S", "T", "N", "Q"]))),
        ("Mut: Neutral -> Charged", (merged["delta_charge"] != 0) & (~merged["wild_type"].isin(["R", "K", "H", "D", "E"])) & (merged["mutant"].isin(["R", "K", "H", "D", "E"]))),
        ("Mut: Large -> Small (dV <= -30)", merged["delta_volume"] <= -30),
        ("Mut: Small -> Large (dV >= 30)", merged["delta_volume"] >= 30),
        ("Mut: Hydrophobic -> Polar", merged["wild_type"].isin(["V", "L", "I", "M", "F", "W", "P"]) & merged["mutant"].isin(["S", "T", "N", "Q", "D", "E", "R", "K"])),
        ("Mut: Polar -> Hydrophobic", merged["wild_type"].isin(["S", "T", "N", "Q", "D", "E", "R", "K"]) & merged["mutant"].isin(["V", "L", "I", "M", "F", "W", "P"]))
    ]
    
    mech_rows = []
    for name, mask in categories:
        sub = merged[mask]
        if len(sub) == 0:
            continue
        s76_sub_sse = float(sub["sq_err_s76"].sum())
        s94_sub_sse = float(sub["sq_err_s94"].sum())
        d_sse = s94_sub_sse - s76_sub_sse
        
        rmse_76 = float(np.sqrt(sub["sq_err_s76"].mean()))
        rmse_94 = float(np.sqrt(sub["sq_err_s94"].mean()))
        mae_76 = float(np.mean(np.abs(sub["y_true"] - sub["y_stage76"])))
        mae_94 = float(np.mean(np.abs(sub["y_true"] - sub["y_stage94"])))
        
        mech_rows.append({
            "Mechanism_or_Group": name,
            "N": len(sub),
            "Baseline_SSE": round(s76_sub_sse, 4),
            "Stage94_SSE": round(s94_sub_sse, 4),
            "Delta_SSE": round(d_sse, 4),
            "Baseline_RMSE": round(rmse_76, 4),
            "Stage94_RMSE": round(rmse_94, 4),
            "Baseline_MAE": round(mae_76, 4),
            "Stage94_MAE": round(mae_94, 4)
        })
        
    df_mech = pd.DataFrame(mech_rows)
    df_mech.to_csv("results/stage94/STAGE94_MECHANISM_PERFORMANCE.csv", index=False)
    print("\nMechanism Performance Summary:")
    print(df_mech.head(10).to_string(index=False))
    
    # -------------------------------------------------------------
    # 3. COMPLEX PERFORMANCE
    # -------------------------------------------------------------
    comp_group = merged.groupby("complex_id").agg(
        N=("y_true", "count"),
        Baseline_SSE=("sq_err_s76", "sum"),
        Stage94_SSE=("sq_err_s94", "sum"),
        N_Deferred=("action", lambda a: (a == "BASE").sum()),
        N_Corrected=("action", lambda a: (a == "CORRECT").sum()),
        N_Tail=("action", lambda a: (a == "TAIL CORRECT").sum())
    ).reset_index()
    
    comp_group["Delta_SSE"] = comp_group["Stage94_SSE"] - comp_group["Baseline_SSE"]
    comp_group["Outcome"] = np.where(comp_group["Delta_SSE"] < -1e-4, "WIN", np.where(comp_group["Delta_SSE"] > 1e-4, "LOSS", "TIE"))
    comp_group = comp_group.sort_values(by="Delta_SSE", ascending=True)
    
    comp_group.to_csv("results/stage94/STAGE94_COMPLEX_PERFORMANCE.csv", index=False)
    print(f"\nComplex Performance Summary (Saved 258 complexes):")
    print(f"  Wins: {int(np.sum(comp_group['Outcome'] == 'WIN'))}")
    print(f"  Losses: {int(np.sum(comp_group['Outcome'] == 'LOSS'))}")
    print(f"  Ties: {int(np.sum(comp_group['Outcome'] == 'TIE'))}")
    print("=" * 80)

if __name__ == "__main__":
    main()
