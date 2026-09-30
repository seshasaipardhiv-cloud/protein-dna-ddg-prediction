"""
18_error_analysis.py — Stage 3 Joint Fusion
Detailed error stratification by mutation subtype, magnitude, structural context.
Identifies failure modes and hard strata.

Outputs:
  results/stage3/ablations/error_stratification.csv
  results/stage3/ablations/top_failure_cases.csv
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts/stage3_joint")
from model_library import compute_metrics

OUT_DIR = "results/stage3"
ABL_DIR = f"{OUT_DIR}/ablations"
OOF_DIR = f"{OUT_DIR}/oof"
os.makedirs(ABL_DIR, exist_ok=True)

TARGET = "normalized_ddg_median"


def main():
    print("=== [STAGE 3 - 18] Error Analysis ===\n")

    best_oof_path = f"{OOF_DIR}/P4_full_rf_oof.parquet"
    if not os.path.exists(best_oof_path):
        print("  ⚠ Best OOF file not found."); return

    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    oof   = pd.read_parquet(best_oof_path)
    merged = train.merge(oof[["mutation_id","y_pred_oof"]], on="mutation_id", how="inner")
    merged = merged.dropna(subset=[TARGET, "y_pred_oof"])
    merged["abs_error"] = (merged[TARGET] - merged["y_pred_oof"]).abs()
    merged["residual"]  = merged["y_pred_oof"] - merged[TARGET]

    strat_rows = []

    def sg(mask, label):
        n = mask.sum()
        if n < 5:
            return
        sub = merged[mask]
        m   = compute_metrics(sub[TARGET].values, sub["y_pred_oof"].values)
        row = {"subgroup": label, "n": int(n), **m}
        strat_rows.append(row)
        print(f"  {label:40s}  n={n:4d}  R²={m['R2']:+.4f}  r={m['r']:+.4f}  MAE={m['mae']:.4f}")

    print("  Stratification results:")
    sg(np.ones(len(merged), dtype=bool), "ALL")
    sg(merged[TARGET] < -0.5, "stabilizing (ΔΔG < -0.5)")
    sg(merged[TARGET] >  0.5, "destabilizing (ΔΔG > +0.5)")
    sg(np.abs(merged[TARGET]) < 0.5, "near-neutral (|ΔΔG| < 0.5)")
    sg(np.abs(merged[TARGET]) < 2.0, "moderate (|ΔΔG| < 2.0)")
    sg(np.abs(merged[TARGET]) >= 2.0, "extreme (|ΔΔG| >= 2.0)")

    if "bio_is_charge_flip" in merged.columns:
        sg(merged["bio_is_charge_flip"] == 1, "charge reversal")
        sg(merged["bio_is_charge_flip"] == 0, "non-charge reversal")

    if "topo_is_core" in merged.columns:
        sg(merged["topo_is_core"] == 1, "interface core")
    if "topo_is_rim" in merged.columns:
        sg(merged["topo_is_rim"] == 1, "interface rim")
    if "topo_is_non_interface" in merged.columns:
        sg(merged["topo_is_non_interface"] == 1, "non-interface")

    if "has_conflict" in merged.columns:
        sg(merged["has_conflict"] == True, "high-conflict")
        sg(merged["has_conflict"] == False, "low-conflict")

    # Save
    pd.DataFrame(strat_rows).to_csv(f"{ABL_DIR}/error_stratification.csv", index=False)

    # Top 20 failure cases (largest abs error in training OOF)
    top_failures = merged.nlargest(20, "abs_error")[
        ["mutation_id","pdb_id",TARGET,"y_pred_oof","abs_error","residual"]
    ]
    top_failures.to_csv(f"{ABL_DIR}/top_failure_cases.csv", index=False)
    print(f"\n  Saved error_stratification.csv ({len(strat_rows)} subgroups)")
    print(f"  Saved top_failure_cases.csv (top 20)")
    print("=== [18] Error Analysis complete ===\n")


if __name__ == "__main__":
    main()


"""
19_ablation.py — Stage 3 Joint Fusion
Modality ablation: remove one block at a time, measure OOF R² drop.
"""
