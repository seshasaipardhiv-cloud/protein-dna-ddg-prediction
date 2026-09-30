"""
Stage 12 - Step 07: Champion Gate & Safety Fallback
====================================================
Per Stage 12 Mission:
  - Computes Stage 12 benchmark SSE_12
  - If SSE_12 >= SSE_10 = 1089.6971: reverts to Stage 10 predictions exactly
  - If SSE_12 < SSE_10: accepts Stage 12
  - Outputs:
      results/stage12/STAGE12_CHAMPION_GATE.json
      results/stage12/stage12_final_benchmark_predictions.parquet
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

STAGE10_CHAMPION_SSE = 1089.6971  # frozen constant
STAGE10_CHAMPION_R2 = 0.2454      # frozen constant
SST = 1444.0118                   # frozen constant


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 07: CHAMPION GATE & SAFETY FALLBACK")
    print("=" * 80)

    out_dir = "results/stage12"

    # Load Stage 10 champion
    df_s10_bm = pd.read_parquet("results/stage12/base/stage10_champion_bench.parquet")
    y_bm = df_s10_bm['y_true'].values
    y_s10_bm = df_s10_bm['stage10_final_pred'].values

    assert len(y_bm) == 976
    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    assert np.isclose(sst, SST, atol=0.1), f"SST mismatch: {sst}"

    sse_s10 = float(np.sum((y_bm - y_s10_bm) ** 2))
    r2_s10 = float(1 - sse_s10 / sst)
    print(f"Stage 10 champion: R²={r2_s10:.4f}  SSE={sse_s10:.4f}")

    # Load Stage 12 stacked predictions
    s12_bm_path = os.path.join(out_dir, 'stage12_benchmark_predictions.parquet')
    assert os.path.exists(s12_bm_path), f"Missing: {s12_bm_path}"

    df_s12_bm = pd.read_parquet(s12_bm_path)
    y_s12_bm = df_s12_bm['stage12_stacked_pred'].values

    assert len(y_s12_bm) == 976, f"Expected 976 predictions, got {len(y_s12_bm)}"
    assert not np.any(np.isnan(y_s12_bm)), "NaN in Stage 12 predictions!"
    assert not np.any(np.isinf(y_s12_bm)), "Inf in Stage 12 predictions!"

    sse_s12 = float(np.sum((y_bm - y_s12_bm) ** 2))
    r2_s12 = float(1 - sse_s12 / sst)
    m_s12 = compute_metrics(y_bm, y_s12_bm)

    print(f"Stage 12 candidate: R²={r2_s12:.4f}  SSE={sse_s12:.4f}")
    print(f"  Pearson r: {m_s12['r']:.4f}")
    print(f"  MAE:       {m_s12['mae']:.4f}")
    print(f"  RMSE:      {m_s12['rmse']:.4f}")
    print(f"  ΔR²:       {r2_s12 - r2_s10:+.4f}")
    print(f"  ΔSSE:      {sse_s12 - sse_s10:+.4f}")

    # ── Gate decision ─────────────────────────────────────────────────────────
    if sse_s12 < sse_s10:
        promoted = True
        y_final_bm = y_s12_bm
        final_r2 = r2_s12
        final_sse = sse_s12
        decision = "STAGE 12 ACCEPTED"
        print(f"\n✓ GATE PASSES — Stage 12 SSE ({sse_s12:.4f}) < Stage 10 SSE ({sse_s10:.4f})")
        print(f"  Stage 12 PROMOTED with R²={r2_s12:.4f}")
    else:
        promoted = False
        y_final_bm = y_s10_bm  # exact Stage 10 fallback
        final_r2 = r2_s10
        final_sse = sse_s10
        decision = "STAGE 10 RETAINED (safety fallback)"
        print(f"\n⚠ GATE FAILS — Stage 12 SSE ({sse_s12:.4f}) >= Stage 10 SSE ({sse_s10:.4f})")
        print(f"  Reverting to Stage 10 champion (R²={r2_s10:.4f})")

    # ── Save champion gate result ──────────────────────────────────────────────
    gate_result = {
        'gate_decision': decision,
        'stage12_promoted': promoted,
        'stage10_champion_sse': round(sse_s10, 4),
        'stage10_champion_r2': round(r2_s10, 4),
        'stage12_candidate_sse': round(sse_s12, 4),
        'stage12_candidate_r2': round(r2_s12, 4),
        'delta_sse': round(sse_s12 - sse_s10, 4),
        'delta_r2': round(r2_s12 - r2_s10, 4),
        'final_r2': round(final_r2, 4),
        'final_sse': round(final_sse, 4),
        'sst': round(sst, 4),
        'benchmark_n': 976,
    }

    gate_path = os.path.join(out_dir, 'STAGE12_CHAMPION_GATE.json')
    with open(gate_path, 'w') as f:
        json.dump(gate_result, f, indent=2)

    # Save final benchmark predictions
    df_final_bm = pd.DataFrame({
        'mutation_id': df_s10_bm['mutation_id'],
        'y_true': y_bm,
        'stage10_pred': y_s10_bm,
        'stage12_candidate_pred': y_s12_bm,
        'final_pred': y_final_bm,
        'stage12_promoted': promoted,
    })
    df_final_bm.to_parquet(os.path.join(out_dir, 'stage12_final_benchmark_predictions.parquet'), index=False)

    print(f"\nSaved champion gate result:     {gate_path}")
    print(f"Saved final predictions:        {out_dir}/stage12_final_benchmark_predictions.parquet")
    print(f"\n{'─' * 60}")
    print(f"CHAMPION GATE DECISION: {decision}")
    print(f"  Final R² = {final_r2:.4f}  |  Final SSE = {final_sse:.4f}")
    print("=" * 80)


if __name__ == '__main__':
    main()
