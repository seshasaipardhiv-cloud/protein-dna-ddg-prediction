"""
Stage 112 — Report
===================
Reads saved results and prints a clean summary table for all experiments.
Also checks decision gate: does any block show paired CI improvement excluding zero
without losing within-complex Spearman?
"""

import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path("artifacts/stage112")

print("=" * 70)
print("STAGE 112 — SUMMARY REPORT")
print("=" * 70)

# ── CV Results ──
cv = pd.read_csv(OUT_DIR / "stage112_cv_results.csv")
print("\n### CV Results (5x5 GroupKFold, Ridge, N=1397)")
print(f"{'Label':<30} {'RelErr':>8} {'CI_lo':>8} {'CI_hi':>8} "
      f"{'WC_Spear':>10} {'S_lo':>7} {'S_hi':>7}")
print("-" * 80)
for _, r in cv.iterrows():
    label = str(r["label"])[:30]
    print(f"{label:<30} {r['rel_err']:>8.4f} {r['rel_err_ci_lo']:>8.4f} "
          f"{r['rel_err_ci_hi']:>8.4f} {r['wc_spearman']:>10.4f} "
          f"{r['spear_ci_lo']:>7.4f} {r['spear_ci_hi']:>7.4f}")

# ── Paired Differences ──
paired_path = OUT_DIR / "stage112_paired_differences.csv"
if paired_path.exists():
    pd_df = pd.read_csv(paired_path)
    print("\n### Paired ΔRelErr vs E0 (positive = improvement over baseline)")
    print(f"{'Exp':<8} {'ΔRelErr':>10} {'CI_lo':>10} {'CI_hi':>10} {'Excl.Zero':>12}")
    print("-" * 55)
    for _, r in pd_df.iterrows():
        flag = "** YES **" if r.get("excludes_zero", False) else ""
        print(f"{r['experiment']:<8} {r['paired_delta_rel_err']:>+10.4f} "
              f"{r['paired_ci_lo']:>+10.4f} {r['paired_ci_hi']:>+10.4f} "
              f"{flag:>12}")

# ── Stratified ──
strat_path = OUT_DIR / "stage112_stratified.csv"
if strat_path.exists():
    strat = pd.read_csv(strat_path)
    print("\n### Stratified Analysis (by source)")
    print(strat.to_string(index=False))

# ── Feature coverage ──
cov_path = OUT_DIR / "stage112_feature_coverage.csv"
if cov_path.exists():
    cov = pd.read_csv(cov_path)
    print("\n### Feature Block Coverage")
    print(cov.to_string(index=False))

# ── Decision gate ──
print("\n### Decision Gate")
print("Criteria: paired CI excludes zero (improvement over E0) AND WC-Spearman not degraded")
e0_row = cv[cv["label"].str.startswith("E0")].iloc[0]
e0_spear = e0_row["wc_spearman"]
if paired_path.exists():
    pd_df = pd.read_csv(paired_path)
    approved = []
    for _, r in pd_df.iterrows():
        exp = r["experiment"]
        cv_row = cv[cv["label"].str.startswith(exp)]
        if len(cv_row) == 0:
            continue
        cv_row = cv_row.iloc[0]
        excl_zero = bool(r.get("excludes_zero", False))
        spear_ok  = cv_row["wc_spearman"] >= e0_spear - 0.005
        if excl_zero and spear_ok:
            approved.append(exp)
            print(f"  ✓ {exp}: APPROVED (paired CI excl. zero, spearman ok)")
        else:
            print(f"  ✗ {exp}: REJECTED (excl_zero={excl_zero}, spear_ok={spear_ok})")
    if approved:
        print(f"\n  → Recommended for production: {approved}")
    else:
        print(f"\n  → No new block meets both criteria. Baseline (E0) is best.")

print("\n" + "=" * 70)
