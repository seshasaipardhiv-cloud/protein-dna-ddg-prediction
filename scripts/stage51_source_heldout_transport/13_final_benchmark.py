"""
Stage 51 - Step 13: Final Frozen Benchmark Evaluation
CRITICAL: This script may only execute if STAGE51_FROZEN_CONFIG.json exists
          and BENCHMARK_FROZEN == true.

If BENCHMARK_FROZEN == false:
  - Record NO_IMPROVEMENT immediately using Stage 41 benchmark predictions
  - Do not load benchmark contact features or compute new predictions

If BENCHMARK_FROZEN == true:
  - Load frozen configuration
  - Apply pre-registered winner transport to benchmark
  - Compute Capital R^2 = 1 - SSE/1444.0118
  - Compare against Stage 41 and Stage 47

Outputs:
  - results/stage51/STAGE51_PREDICTIONS.csv
  - results/stage51/stage51_benchmark_metrics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import (
    STAGE51_RESULTS_DIR, BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION, TARGET_R2, TARGET_SSE,
    compute_metrics
)


def apply_winner_to_benchmark(winner_type, winner_params, y41_bm, c_bm,
                               c_tr_full, e41_tr_full, sorted_abs_c_tr=None):
    """Apply frozen winner transport to benchmark data."""
    from sklearn.linear_model import HuberRegressor
    from sklearn.isotonic import IsotonicRegression

    if winner_type in ("sign_only", "conservative_sign"):
        beta = float(winner_params.get("beta", 0.0))
        return y41_bm + beta * np.sign(c_bm)

    elif winner_type == "clipped_linear":
        beta     = float(winner_params.get("beta", 0.10))
        clip_val = float(winner_params.get("clip_val", 1.0))
        return y41_bm + np.clip(beta * c_bm, -clip_val, clip_val)

    elif winner_type == "median_amplitude":
        beta = float(winner_params.get("beta", 0.0))
        return y41_bm + beta * c_bm

    elif winner_type == "huber_regression":
        beta = float(winner_params.get("beta", 0.0))
        return y41_bm + beta * c_bm

    elif winner_type == "rank_normalized":
        gamma = float(winner_params.get("gamma", 0.30))
        if sorted_abs_c_tr is None:
            sorted_abs_c_tr = np.sort(np.abs(c_tr_full))
        N_tr = len(sorted_abs_c_tr)
        rank_bm = np.array([
            np.searchsorted(sorted_abs_c_tr, abs_c) / N_tr
            for abs_c in np.abs(c_bm)
        ])
        return y41_bm + gamma * rank_bm * np.sign(c_bm)

    elif winner_type == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(c_tr_full, e41_tr_full)
        return y41_bm + iso.predict(c_bm)

    elif winner_type == "stage47_frozen":
        cfg_path = PROJECT_ROOT / "results" / "stage47" / "STAGE47_FROZEN_CONFIG.json"
        with open(cfg_path) as f:
            s47_cfg = json.load(f)
        coefs = s47_cfg.get("stage47_contact_coefficients", [0.0333])
        if isinstance(coefs, list):
            coefs = np.array(coefs)
        delta = coefs[0] * c_bm if len(coefs) == 1 else coefs[0] * c_bm + coefs[1] * c_bm**2
        return y41_bm + delta

    else:
        return y41_bm.copy()


def run_final_benchmark():
    print("=" * 80)
    print("STAGE 51 - STEP 13: FINAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Gate check
    config_path = STAGE51_RESULTS_DIR / "STAGE51_FROZEN_CONFIG.json"
    if not config_path.exists():
        raise RuntimeError(
            f"FATAL: Frozen config not found: {config_path}. Run Step 12 first."
        )
    with open(config_path) as f:
        frozen_cfg = json.load(f)

    benchmark_frozen = frozen_cfg.get("BENCHMARK_FROZEN", False)
    decision         = frozen_cfg["decision"]
    winner_id        = frozen_cfg["winner_candidate_id"]
    winner_params    = frozen_cfg.get("winner_params") or {}
    winner_type      = winner_params.get("type", "none")

    print(f"Config hash:        {frozen_cfg.get('config_hash', 'N/A')}")
    print(f"Decision:           {decision}")
    print(f"BENCHMARK_FROZEN:   {benchmark_frozen}")
    print(f"Winner:             [{winner_id}] type={winner_type}")

    # 2. Load benchmark reference predictions
    s41_df = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    s47_df = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    s50_df = pd.read_csv(PROJECT_ROOT / "results" / "stage50" / "STAGE50_PREDICTIONS.csv")

    assert len(s41_df) == BENCHMARK_N, f"S41 row count: {len(s41_df)} vs {BENCHMARK_N}"

    y_true_bm = s41_df["y_true"].values.astype(np.float64)
    y_s41_bm  = s41_df["y_stage41"].values.astype(np.float64)
    y_s47_bm  = s47_df["y_stage47"].values.astype(np.float64)
    cids_bm   = s41_df["complex_id"].values

    # 3. Compute Stage 51 benchmark predictions
    if benchmark_frozen:
        print("\n[GATE CHECK PASSED] Proceeding with benchmark evaluation...")

        # Load benchmark contact features (from Stage 48)
        feat_bm_data = np.load(
            PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz",
            allow_pickle=True
        )
        X_bm_A    = feat_bm_data["X_bm_A"].astype(np.float64)[:, :1]  # CN channel
        c_bm      = X_bm_A[:, 0]

        # Load training contact features for isotonic/rank transforms
        feat_tr_data = np.load(STAGE51_RESULTS_DIR / "stage51_contact_features.npz",
                               allow_pickle=True)
        c_tr_full   = feat_tr_data["X_tr_A"][:, 0].astype(np.float64)
        e41_tr_full = feat_tr_data["e41_tr"].astype(np.float64)
        sorted_abs_c_tr = np.sort(np.abs(c_tr_full))

        y_s51_bm = apply_winner_to_benchmark(
            winner_type, winner_params, y_s41_bm, c_bm,
            c_tr_full, e41_tr_full, sorted_abs_c_tr
        )
        contact_correction = y_s51_bm - y_s41_bm

    else:
        print("\n[NO_IMPROVEMENT DECLARED — no new benchmark computation]")
        y_s51_bm = y_s41_bm.copy()
        contact_correction = np.zeros(BENCHMARK_N)

    # 4. Compute metrics
    m51 = compute_metrics(y_true_bm, y_s51_bm)
    m41 = compute_metrics(y_true_bm, y_s41_bm)
    m47 = compute_metrics(y_true_bm, y_s47_bm)

    delta_r2_vs_41  = m51["r2"] - m41["r2"]
    delta_sse_vs_41 = m51["sse"] - m41["sse"]
    delta_r2_vs_47  = m51["r2"] - m47["r2"]
    delta_sse_vs_47 = m51["sse"] - m47["sse"]

    beats_s41 = m51["r2"] > m41["r2"] and m51["sse"] < m41["sse"]
    beats_s47 = m51["r2"] > TARGET_R2 and m51["sse"] < TARGET_SSE

    print("\n" + "=" * 80)
    print(f"STAGE 51 BENCHMARK RESULTS (N={BENCHMARK_N}, SST={BENCHMARK_SST})")
    print("=" * 80)
    print(f"  Stage 51 Capital R²: {m51['r2']:.6f}")
    print(f"  Stage 51 SSE:        {m51['sse']:.4f}")
    print(f"  Stage 51 MAE:        {m51['mae']:.4f}")
    print(f"  Stage 51 Pearson r:  {m51['pearson_r']:.4f}")
    print("-" * 80)
    print(f"  Stage 41 (Validated): R²={m41['r2']:.6f}, SSE={m41['sse']:.4f}")
    print(f"    Δ R²:  {delta_r2_vs_41:+.6f}")
    print(f"    Δ SSE: {delta_sse_vs_41:+.4f}")
    print(f"  Stage 47 (Provisional): R²={m47['r2']:.6f}, SSE={m47['sse']:.4f}")
    print(f"    Δ R²:  {delta_r2_vs_47:+.6f}")
    print(f"    Δ SSE: {delta_sse_vs_47:+.4f}")
    print("-" * 80)
    print(f"  Beats Stage 41 (Validated Baseline): {beats_s41}")
    print(f"  Beats Stage 47 (Provisional Target): {beats_s47}")

    # 5. Save predictions
    df_out = pd.DataFrame({
        "mutation_id": s41_df.get("mutation_id", pd.Series(range(BENCHMARK_N))).values,
        "complex_id": cids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "y_stage47": y_s47_bm,
        "contact_correction": contact_correction,
        "y_stage51": y_s51_bm,
        "residual_stage51": y_true_bm - y_s51_bm
    })
    out_preds = STAGE51_RESULTS_DIR / "STAGE51_PREDICTIONS.csv"
    df_out.to_csv(out_preds, index=False)

    # 6. Save metrics
    benchmark_metrics = {
        "stage": 51,
        "decision": decision,
        "winner_candidate_id": winner_id,
        "n_samples": BENCHMARK_N,
        "n_complexes": BENCHMARK_N_COMPLEXES,
        "benchmark_sst": BENCHMARK_SST,
        "metrics_stage51": m51,
        "metrics_stage41": m41,
        "metrics_stage47": m47,
        "deltas_vs_stage41": {
            "delta_r2": delta_r2_vs_41,
            "delta_sse": delta_sse_vs_41,
            "delta_mae": m51["mae"] - m41["mae"],
            "delta_pearson_r": m51["pearson_r"] - m41["pearson_r"]
        },
        "deltas_vs_stage47": {
            "delta_r2": delta_r2_vs_47,
            "delta_sse": delta_sse_vs_47
        },
        "success_status": {
            "beats_stage41": beats_s41,
            "beats_stage47": beats_s47
        }
    }

    out_metrics = STAGE51_RESULTS_DIR / "stage51_benchmark_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump(benchmark_metrics, f, indent=2)

    print(f"\n[OK] Predictions saved to: {out_preds}")
    print(f"[OK] Metrics saved to: {out_metrics}")
    print("=" * 80)
    return benchmark_metrics


if __name__ == "__main__":
    run_final_benchmark()
