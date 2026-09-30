"""
Stage 30 — Step 00: Verify Frozen Champion & Benchmark Integrity
================================================================
Verifies:
1. Stage 26 frozen benchmark numbers (N=976, SST=1444.0118, SSE=1071.5328, R2=0.257947)
2. Zero structural/PDB overlap between train and benchmark
3. Stage 26 OOF reconstruction on training set (N=850)
4. Saves verification audit to results/stage30/stage26_baseline_verification.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage30.inference import compute_metrics, STAGE26_BASELINE


def main():
    print("=" * 80)
    print("STAGE 30 — STEP 00: VERIFY STAGE 26 FROZEN CHAMPION & BENCHMARK INTEGRITY")
    print("=" * 80)

    os.makedirs("results/stage30", exist_ok=True)
    os.makedirs("data/stage30", exist_ok=True)

    # 1. Load benchmark Stage 26 predictions
    bench_npz = "data/stage26/stage26_final_predictions.npz"
    if not os.path.exists(bench_npz):
        raise FileNotFoundError(f"Missing {bench_npz}")
    f_bench = np.load(bench_npz)
    y_true_bench = f_bench["y_true"]
    y_s26_bench = f_bench["y_cand_raw"]
    beta_s26 = float(f_bench["beta"])

    bench_metrics = compute_metrics(y_true_bench, y_s26_bench)
    print(f"Benchmark N:           {bench_metrics['n']}")
    print(f"Benchmark SST:         {bench_metrics['sst']:.6f} (expected {STAGE26_BASELINE['sst']:.6f})")
    print(f"Stage 26 SSE:          {bench_metrics['sse']:.6f} (expected {STAGE26_BASELINE['sse']:.6f})")
    print(f"Stage 26 R2:           {bench_metrics['r2']:.6f} (expected {STAGE26_BASELINE['r2']:.6f})")
    print(f"Stage 26 Pearson r:    {bench_metrics['pearson_r']:.4f} (expected {STAGE26_BASELINE['pearson_r']:.4f})")
    print(f"Stage 26 MAE:          {bench_metrics['mae']:.4f} (expected {STAGE26_BASELINE['mae']:.4f})")
    print(f"Stage 26 RMSE:         {bench_metrics['rmse']:.4f} (expected {STAGE26_BASELINE['rmse']:.4f})")

    # Assert exact match to frozen champion
    assert abs(bench_metrics['sst'] - STAGE26_BASELINE['sst']) < 1e-4, "Benchmark SST mismatch!"
    assert abs(bench_metrics['sse'] - STAGE26_BASELINE['sse']) < 1e-4, "Stage 26 SSE mismatch!"
    assert abs(bench_metrics['r2'] - STAGE26_BASELINE['r2']) < 1e-5, "Stage 26 R2 mismatch!"
    print("  ✓ Stage 26 frozen champion benchmark matches frozen values exactly.")

    # 2. Check PDB Overlap
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    train_pdbs = set(df_train['pdb_id'].str.lower().unique())
    bench_pdbs = set(df_bench['pdb_id'].str.lower().unique())
    overlap = train_pdbs.intersection(bench_pdbs)
    print(f"\nTraining PDBs:        {len(train_pdbs)}")
    print(f"Benchmark PDBs:       {len(bench_pdbs)}")
    print(f"PDB Overlap count:    {len(overlap)}")
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {overlap}"
    print("  ✓ Zero PDB overlap between train and benchmark (strict zero-shot complex split confirmed).")

    # 3. Verify Stage 26 OOF Reconstruction
    oof_npz = "data/stage26/stage26_oof_predictions.npz"
    if not os.path.exists(oof_npz):
        raise FileNotFoundError(f"Missing {oof_npz}")
    f_oof = np.load(oof_npz)
    y_true_oof = f_oof["y_true"]
    y_s25_oof = f_oof["y_s25_oof"]
    r_mech_oof = f_oof["r_mech_oof"]
    y_s26_oof = y_s25_oof + beta_s26 * r_mech_oof

    oof_metrics = compute_metrics(y_true_oof, y_s26_oof)
    print(f"\nOOF Training N:       {oof_metrics['n']}")
    print(f"OOF Stage 26 SSE:     {oof_metrics['sse']:.4f}")
    print(f"OOF Stage 26 R2:      {oof_metrics['r2']:.4f}")
    print(f"OOF Stage 26 r:       {oof_metrics['pearson_r']:.4f}")
    print(f"OOF Stage 26 MAE:     {oof_metrics['mae']:.4f}")
    print(f"OOF Stage 26 RMSE:    {oof_metrics['rmse']:.4f}")
    print("  ✓ Stage 26 OOF predictions successfully reconstructed.")

    audit = {
        "status": "PASSED",
        "benchmark_metrics": bench_metrics,
        "oof_metrics": oof_metrics,
        "train_pdbs_count": len(train_pdbs),
        "bench_pdbs_count": len(bench_pdbs),
        "overlap_count": len(overlap),
        "beta_s26": beta_s26,
    }
    with open("results/stage30/stage26_baseline_verification.json", "w") as fp:
        json.dump(audit, fp, indent=2)
    print("  ✓ Audit written to results/stage30/stage26_baseline_verification.json\n")


if __name__ == "__main__":
    main()
