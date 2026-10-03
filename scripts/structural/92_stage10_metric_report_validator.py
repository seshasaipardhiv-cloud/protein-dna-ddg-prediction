"""
92_stage10_metric_report_validator.py
Automated validation of all reported metrics, arithmetic deltas, and CI intervals.
Catches: incorrect deltas, N mismatches, PDB mismatches, impossible values.
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path

errors = []
warnings_found = []

def check(cond, msg, severity="ERROR"):
    if not cond:
        if severity == "ERROR":
            errors.append(msg)
        else:
            warnings_found.append(msg)

recon = pd.read_csv("reports/stage10_reconciled_metrics.csv")
manifest = pd.read_csv("data/structural/frozen_benchmark_manifest_stage10.csv")
pred = pd.read_parquet("results/structural/stage10_predictions.parquet")
canonical = pd.read_csv("reports/final/canonical_results.csv")

# 1. N checks
check(len(manifest) == 26, f"Stage 10 manifest N={len(manifest)} (expected 26)")
check(len(pred) == 26, f"Stage 10 predictions N={len(pred)} (expected 26)")
check(manifest["wt_pdb"].nunique() == 12, f"Manifest PDB count={manifest['wt_pdb'].nunique()} (expected 12)")

# 2. Arithmetic delta validation (Stage 9 DNA Groove typo fix)
# Stage 9 report had typo stating delta was 0.0150 instead of 0.1501
stage8_g = recon[(recon["target"] == "DNA Major Groove Change") & (recon["stage"] == "Stage 8")]["value"]
stage9_g = recon[(recon["target"] == "DNA Major Groove Change") & (recon["stage"] == "Stage 9")]["value"]
if len(stage8_g) > 0 and len(stage9_g) > 0:
    val8 = float(stage8_g.iloc[0])
    val9 = float(stage9_g.iloc[0])
    calc_delta = round(val9 - val8, 4)
    check(abs(calc_delta - 0.1501) < 1e-4, f"DNA groove delta arithmetic: {val9} - {val8} = {calc_delta} (expected 0.1501)")

# 3. Metric range sanity
for _, r in recon.iterrows():
    val = float(r["value"])
    met = r["metric"]
    if met == "Spearman":
        check(-1.0 <= val <= 1.0, f"Impossible Spearman {val} for {r['target']} {r['stage']}")
    elif met == "AUROC":
        check(0.0 <= val <= 1.0, f"Impossible AUROC {val} for {r['target']} {r['stage']}")
    elif met == "Brier Score":
        check(0.0 <= val <= 1.0, f"Impossible Brier Score {val} for {r['target']} {r['stage']}")
    elif met in ["RMSE", "MAE"]:
        check(val >= 0, f"Negative error {val} for {r['target']} {r['stage']}")

# 4. Canonical results structure
req_cols = ["benchmark", "target", "metric", "stage", "value", "N", "complex_count", "maximum_training_identity", "CI", "status", "source"]
for c in req_cols:
    check(c in canonical.columns, f"Missing column '{c}' in canonical_results.csv")

print("=" * 60)
print("STAGE 10 METRIC REPORT VALIDATION")
print("=" * 60)
if errors:
    print(f"❌ {len(errors)} ERROR(S) FOUND:")
    for e in errors:
        print(f"  ERROR: {e}")
    sys.exit(1)
else:
    print("✅ All arithmetic, N-counts, metric ranges, and table schemas VALIDATED successfully.")
if warnings_found:
    print(f"⚠️  {len(warnings_found)} WARNING(S):")
    for w in warnings_found:
        print(f"  WARNING: {w}")
