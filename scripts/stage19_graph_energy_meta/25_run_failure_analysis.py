"""
Stage 19 - Step 25: Execute Failure Analysis & Error Stratification
===================================================================
Per Stage 19 Section 45:
Decomposes error distributions across biological and physical categories:
  - Mutation type: Protein vs DNA
  - Charge-changing vs neutral mutations
  - H-bond altering mutations
  - Aromatic / stacking mutations
  - Large effect (|ΔΔG| > 1.5 kcal/mol) vs small effect
  - High graph-edit magnitude vs subtle perturbations
Outputs results/stage19/stage19_failure_analysis.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 25: EXECUTE FAILURE ANALYSIS & ERROR STRATIFICATION")
    print("=" * 80)

    df_preds = pd.read_csv("results/stage19/STAGE19_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_final = df_preds['stage19_pred'].values
    y_champ = df_preds['champion_pred'].values

    abs_err_final = np.abs(y_true - y_final)
    abs_err_champ = np.abs(y_true - y_champ)

    # Stratifications
    is_charge = (np.abs(df_preds['dE_elec'].values) > 0.5)
    is_hbond = (np.abs(df_preds['dE_hbond'].values) > 0.5)
    is_stack = (np.abs(df_preds['dE_stack'].values) > 0.5)
    is_large = (np.abs(y_true) > 1.5)
    is_high_edit = (df_preds['graph_edit_magnitude'].values > np.median(df_preds['graph_edit_magnitude'].values))

    strata = [
        ("Overall Benchmark", np.ones(len(y_true), dtype=bool)),
        ("Charge-Changing", is_charge),
        ("Neutral / Non-Charge", ~is_charge),
        ("H-Bond Altering", is_hbond),
        ("Aromatic / Stacking", is_stack),
        ("Large Effect (|ΔΔG| > 1.5)", is_large),
        ("Small Effect (|ΔΔG| <= 1.5)", ~is_large),
        ("High Graph Edit Magnitude", is_high_edit),
        ("Low Graph Edit Magnitude", ~is_high_edit)
    ]

    records = []
    print("Subgroup Error Decomposition:")
    for name, mask in strata:
        n_sub = int(mask.sum())
        if n_sub < 5:
            continue
        mae_final = float(np.mean(abs_err_final[mask]))
        mae_champ = float(np.mean(abs_err_champ[mask]))
        rmse_final = float(np.sqrt(np.mean(abs_err_final[mask] ** 2)))
        rmse_champ = float(np.sqrt(np.mean(abs_err_champ[mask] ** 2)))
        r_final = float(np.corrcoef(y_true[mask], y_final[mask])[0, 1]) if np.std(y_final[mask]) > 1e-6 else 0.0

        records.append({
            "stratum": name,
            "sample_count": n_sub,
            "mae_stage19": mae_final,
            "mae_champion": mae_champ,
            "rmse_stage19": rmse_final,
            "rmse_champion": rmse_champ,
            "pearson_r_stage19": r_final
        })
        print(f"  {name:30s} (N={n_sub:3d}): MAE={mae_final:.4f} (Champ MAE={mae_champ:.4f}), r={r_final:+.4f}")

    df_out = pd.DataFrame(records)
    csv_path = "results/stage19/stage19_failure_analysis.csv"
    df_out.to_csv(csv_path, index=False)

    summary = {
        "strata_analyzed": len(records),
        "total_benchmark": len(y_true),
        "status": "FAILURE_ANALYSIS_COMPLETE"
    }
    with open("results/stage19/stage19_failure_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved failure analysis to {csv_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()
