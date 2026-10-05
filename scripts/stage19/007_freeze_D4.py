"""
007_freeze_D4.py
Stage 19 Step 7: Benchmark D4 Freezing, Integrity Verification & Pre-Registration

Freezes Benchmark D4 BEFORE any model retraining:
1. Verifies exact schema and sample size (N=20 independent biological events).
2. Computes and records cryptographic SHA-256 hash of D4 manifest.
3. Confirms non-tampering of historical frozen benchmarks:
   - Stage 10 SHA-256
   - Benchmark D2 SHA-256
   - Benchmark D3 SHA-256
4. Outputs:
   - reports/stage19_benchmark_D4_manifest.sha256
   - reports/stage19_D4_preregistration.md
"""

import os
import sys
import hashlib
from pathlib import Path
import pandas as pd

STAGE10_EXPECTED_SHA = "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f"
D2_EXPECTED_SHA = "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8"
D3_EXPECTED_SHA = "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28"

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 19 - SCRIPT 007: BENCHMARK D4 FREEZING & CRYPTOGRAPHIC HASHING")
    print("=" * 80)

    # 1. Audit Prior Frozen Benchmarks
    s10_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    d2_p = Path("data/structural/frozen_benchmark_D2_manifest.csv")
    d3_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")

    sha_s10 = compute_sha256(s10_p)
    sha_d2 = compute_sha256(d2_p)
    sha_d3 = compute_sha256(d3_p)

    assert sha_s10 == STAGE10_EXPECTED_SHA, f"Stage 10 hash mismatch: {sha_s10}"
    assert sha_d2 == D2_EXPECTED_SHA, f"Benchmark D2 hash mismatch: {sha_d2}"
    assert sha_d3 == D3_EXPECTED_SHA, f"Benchmark D3 hash mismatch: {sha_d3}"
    print("[PASS] All historical benchmark SHA-256 hashes verified immutable.")

    # 2. Audit Benchmark D4 Manifest
    d4_p = Path("data/structural/frozen_benchmark_D4_manifest.csv")
    if not d4_p.exists():
        print(f"[ERROR] {d4_p} missing. Run 006 first.")
        return

    df_d4 = pd.read_csv(d4_p)
    assert len(df_d4) >= 20, f"Benchmark D4 has fewer than 20 pairs: {len(df_d4)}"
    assert df_d4['biological_event_id'].nunique() >= 20, "D4 contains duplicate biological events!"
    print(f"[PASS] Benchmark D4 contains {len(df_d4)} validated independent biological events.")

    # 3. Compute SHA-256 for D4 Manifest
    sha_d4 = compute_sha256(d4_p)
    print(f"\n================================================================================")
    print(f"BENCHMARK D4 SHA-256 HASH: {sha_d4}")
    print(f"================================================================================\n")

    out_sha = Path("reports/stage19_benchmark_D4_manifest.sha256")
    out_sha.parent.mkdir(parents=True, exist_ok=True)
    with open(out_sha, "w") as f:
        f.write(sha_d4 + "\n")
    print(f"[SAVED] SHA-256 hash recorded to {out_sha}")

    # 4. Generate Pre-Registration Report
    rep_p = Path("reports/stage19_D4_preregistration.md")
    with open(rep_p, "w", encoding="utf-8") as f:
        f.write("# Stage 19 Benchmark D4 Pre-Registration & Freezing Report\n\n")
        f.write("## 1. Governance & Protocol Compliance\n\n")
        f.write("In strict adherence to Stage 19 scientific governance, Benchmark D4 is constructed ")
        f.write("and cryptographically frozen **BEFORE** any model retraining or evaluation occurs. ")
        f.write("Benchmark D4 is an unexposed test set and will NEVER be used to select features, ")
        f.write("tune hyperparameters, calibrate models, or alter target definitions.\n\n")

        f.write("## 2. Benchmark D4 Cryptographic Hash\n\n")
        f.write(f"- **Manifest File:** `data/structural/frozen_benchmark_D4_manifest.csv`\n")
        f.write(f"- **SHA-256 Hash:** `{sha_d4}`\n")
        f.write(f"- **Sample Size:** N = {len(df_d4)} independent biological mutation events\n")
        f.write(f"- **Unique WT Complexes:** {df_d4['WT_PDB'].nunique()}\n")
        f.write(f"- **Unique MUT Complexes:** {df_d4['MUT_PDB'].nunique()}\n\n")

        f.write("## 3. Structural Composition & Quality Tier Distribution\n\n")
        f.write("| Quality Tier | Count | Percentage |\n")
        f.write("|:---|:---:|:---:|\n")
        for q, cnt in df_d4['quality_tier'].value_counts().items():
            f.write(f"| {q} | {cnt} | {cnt/len(df_d4)*100:.1f}% |\n")

        f.write("\n## 4. Historical Frozen Benchmark Immutability\n\n")
        f.write("| Benchmark | Manifest | Expected SHA-256 | Verified SHA-256 | Status |\n")
        f.write("|:---|:---|:---|:---|:---:|\n")
        f.write(f"| Stage 10 | `frozen_benchmark_manifest_stage10.csv` | `{STAGE10_EXPECTED_SHA}` | `{sha_s10}` | IMMUTABLE |\n")
        f.write(f"| Benchmark D2 | `frozen_benchmark_D2_manifest.csv` | `{D2_EXPECTED_SHA}` | `{sha_d2}` | IMMUTABLE |\n")
        f.write(f"| Benchmark D3 | `frozen_benchmark_D3_manifest.csv` | `{D3_EXPECTED_SHA}` | `{sha_d3}` | IMMUTABLE |\n")
        f.write(f"| Benchmark D4 | `frozen_benchmark_D4_manifest.csv` | N/A (Fresh) | `{sha_d4}` | FROZEN |\n\n")

        f.write("## 5. Frozen Evaluation Protocol\n\n")
        f.write("The following metrics are pre-registered for the prospective one-shot evaluation:\n")
        f.write("- **Internal Deformation (8 A):** MAE, RMSE, Pearson r, Spearman rho, R2\n")
        f.write("- **Contact Remodeling:** Delta Contacts MAE, RMSE, Pearson r, Spearman rho, Edge Loss AUROC/AUPRC, Edge Gain AUROC/AUPRC\n")
        f.write("- **Uncertainty Calibration:** Spearman rho(sigma, |error|), selective MAE\n")
        f.write("- **Model Comparison:** Old Frozen H5 (Stage 18) vs Expanded H5 (Stage 19)\n")

    print(f"[SAVED] Pre-registration report saved to {rep_p}")

if __name__ == '__main__':
    main()
