"""
17_uncertainty.py — Stage 3 Joint Fusion
Post-hoc uncertainty analysis.
Reports aleatoric (from experimental std), epistemic (from fold variance),
and prediction interval coverage.

Outputs:
  results/stage3/uncertainty/uncertainty_report.csv
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts/stage3_joint")
from model_library import compute_metrics

OUT_DIR  = "results/stage3"
UNC_DIR  = f"{OUT_DIR}/uncertainty"
OOF_DIR  = f"{OUT_DIR}/oof"
os.makedirs(UNC_DIR, exist_ok=True)

TARGET = "normalized_ddg_median"


def main():
    print("=== [STAGE 3 - 17] Uncertainty Analysis ===\n")

    if not os.path.exists(f"{OUT_DIR}/train_manifest.parquet"):
        print("  ⚠ Train manifest not found."); return

    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")

    # ── 1. Aleatoric uncertainty (experimental spread) ──
    if "normalized_ddg_std" in train.columns:
        std = train["normalized_ddg_std"].fillna(1.0)
        print(f"  Aleatoric uncertainty (exp. std):")
        print(f"    Mean ± SD: {std.mean():.3f} ± {std.std():.3f} kcal/mol")
        print(f"    High-conflict (std > 1.0): {(std > 1.0).sum()} / {len(std)}")
        print(f"    Low-conflict  (std < 0.3): {(std < 0.3).sum()} / {len(std)}")

    # ── 2. Epistemic uncertainty (fold-to-fold variance) ──
    oof_files = [f for f in os.listdir(OOF_DIR) if f.endswith("_oof.parquet")]
    if oof_files:
        preds = {}
        for fname in oof_files:
            df = pd.read_parquet(os.path.join(OOF_DIR, fname))
            if "y_pred_oof" in df.columns:
                preds[fname.replace("_oof.parquet","")] = df.set_index("mutation_id")["y_pred_oof"]

        if len(preds) >= 2:
            pred_df = pd.DataFrame(preds)
            epistemic_std = pred_df.std(axis=1)
            print(f"\n  Epistemic uncertainty (model disagreement):")
            print(f"    Mean ± SD: {epistemic_std.mean():.3f} ± {epistemic_std.std():.3f}")
            print(f"    High epistemic (std > 0.5): {(epistemic_std > 0.5).sum()} mutations")

            # Correlation: do uncertain predictions correspond to large errors?
            best_oof_file = f"{OOF_DIR}/P4_full_rf_oof.parquet"
            if os.path.exists(best_oof_file):
                best_oof = pd.read_parquet(best_oof_file).set_index("mutation_id")
                aligned = best_oof.join(epistemic_std.rename("epist_std"), how="inner")
                aligned["abs_error"] = (aligned[TARGET] - aligned["y_pred_oof"]).abs()
                r_val, _ = pearsonr(
                    aligned["epist_std"].dropna(),
                    aligned["abs_error"][aligned["epist_std"].notna()]
                )
                print(f"    r(epistemic_std, abs_error): {r_val:.4f}")

    # ── 3. 95% prediction interval coverage (empirical) ──
    # Using best OOF model
    best_oof_path = f"{OOF_DIR}/P4_full_rf_oof.parquet"
    if os.path.exists(best_oof_path):
        df = pd.read_parquet(best_oof_path).dropna(subset=[TARGET, "y_pred_oof"])
        residuals = df[TARGET].values - df["y_pred_oof"].values
        ci_95 = np.percentile(np.abs(residuals), 95)
        print(f"\n  95% prediction interval (empirical):")
        print(f"    ±{ci_95:.3f} kcal/mol covers 95% of training residuals")

    # ── 4. High-conflict mutation performance ──
    if "has_conflict" in train.columns and os.path.exists(best_oof_path):
        oof = pd.read_parquet(best_oof_path)
        merged = train[["mutation_id","has_conflict",TARGET]].merge(
            oof[["mutation_id","y_pred_oof"]], on="mutation_id", how="inner"
        ).dropna()
        low  = merged[~merged["has_conflict"]]
        high = merged[merged["has_conflict"]]
        print(f"\n  Performance by conflict level:")
        if len(low) > 10:
            m_low = compute_metrics(low[TARGET].values, low["y_pred_oof"].values)
            print(f"    Low-conflict  (n={len(low)}): R²={m_low['R2']:.4f}  r={m_low['r']:.4f}  MAE={m_low['mae']:.4f}")
        if len(high) > 10:
            m_high = compute_metrics(high[TARGET].values, high["y_pred_oof"].values)
            print(f"    High-conflict (n={len(high)}): R²={m_high['R2']:.4f}  r={m_high['r']:.4f}  MAE={m_high['mae']:.4f}")

    # Save report
    report = {
        "n_total": int(len(train)),
        "n_high_conflict": int((train.get("has_conflict", pd.Series([False]*len(train)))).sum()),
        "mean_exp_std": float(train["normalized_ddg_std"].mean()) if "normalized_ddg_std" in train.columns else None,
    }
    pd.DataFrame([report]).to_csv(f"{UNC_DIR}/uncertainty_report.csv", index=False)
    print(f"\n  Saved uncertainty report to {UNC_DIR}/")
    print("=== [17] Uncertainty Analysis complete ===\n")


if __name__ == "__main__":
    main()
