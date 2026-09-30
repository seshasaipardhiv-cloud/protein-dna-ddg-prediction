"""
Stage 52 - Step 20: Final Frozen Benchmark Evaluation
CRITICAL: This is the ONLY script authorized to open benchmark targets and data.
Executes strictly after STAGE52_FROZEN_CONFIG.json is pre-registered and hashed.
Logs access in results/stage52/BENCHMARK_ACCESS_LOG.json.

Evaluates on frozen benchmark (N=976, 93 unseen complexes, SST=1444.0118).
Calculates Capital R^2 = 1 - SSE / 1444.0118, MAE, RMSE, Pearson r.
Produces:
  - results/stage52/STAGE52_PREDICTIONS.csv
  - results/stage52/stage52_benchmark_metrics.json
"""

import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import (
    STAGE52_RESULTS_DIR, BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    TRAINING_N, STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION,
    compute_metrics, log_benchmark_access
)
from src.models.stage35.feature_blocks import GRAPH_COLS, PHYSICOCHEMICAL_COLS, DYNAMICS_COLS


def build_benchmark_candidate_matrix(active_names):
    """Constructs the benchmark candidate correction matrix C_bm for active experts."""
    # 1. Load benchmark predictions from Stage 41, 47, 44, 39, 36
    df_s41 = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    df_s47 = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    df_s44 = pd.read_csv(PROJECT_ROOT / "results" / "stage44" / "STAGE44_PREDICTIONS.csv")
    df_s39 = pd.read_csv(PROJECT_ROOT / "results" / "stage39" / "STAGE39_PREDICTIONS.csv")
    
    y_s41_bm = df_s41["y_stage41"].values.astype(np.float64)
    assert len(y_s41_bm) == BENCHMARK_N

    # Load contact features
    z48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    X_bm_A = z48["X_bm_A"].astype(np.float64)
    X_tr_A = z48["X_tr_A"].astype(np.float64)
    X_tr_quad = z48["X_tr_quad"].astype(np.float64)
    X_bm_quad = z48["X_bm_quad"].astype(np.float64)
    e41_tr = z48["e41_tr"].astype(np.float64)

    # Load training and benchmark mcsm features
    df_mcsm_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "mcsm_features_train.parquet")
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_mcsm_prot = df_mcsm_tr[prot_mask].copy().reset_index(drop=True)
    df_mcsm_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "mcsm_features_bench.parquet")
    y_true_tr = z48["y_true_tr"].astype(np.float64)

    # Load Channel A and Channel B benchmark predictions
    chA = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_a_preds.npz", allow_pickle=True)
    p_A_bm = np.clip(chA['p_A_bench'].astype(np.float64) - np.mean(chA['p_A_oof'][prot_mask]), -1.0, 1.0)

    chB = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_b_preds.npz", allow_pickle=True)
    p_B_bm = np.clip(chB['p_B_bench'].astype(np.float64) - np.mean(chB['p_B_oof'][prot_mask]), -1.0, 1.0)

    # Map candidate name -> benchmark correction vector
    corrections = {}

    # Expert B (Geometry)
    X_geom_tr = np.nan_to_num(df_mcsm_prot[GRAPH_COLS].values.astype(np.float64), nan=0.0)
    X_geom_bm = np.nan_to_num(df_mcsm_bm[GRAPH_COLS].values.astype(np.float64), nan=0.0)
    m_geom = Ridge(alpha=10.0, random_state=42).fit(X_geom_tr, y_true_tr)
    corrections["expert_B"] = m_geom.predict(X_geom_bm) - y_s41_bm

    # Expert C (Physicochemical)
    X_phys_tr = np.nan_to_num(df_mcsm_prot[PHYSICOCHEMICAL_COLS].values.astype(np.float64), nan=0.0)
    X_phys_bm = np.nan_to_num(df_mcsm_bm[PHYSICOCHEMICAL_COLS].values.astype(np.float64), nan=0.0)
    m_phys = Ridge(alpha=10.0, random_state=42).fit(X_phys_tr, y_true_tr)
    corrections["expert_C"] = m_phys.predict(X_phys_bm) - y_s41_bm

    # Expert D (H-bond / Channel A)
    corrections["expert_D"] = p_A_bm

    # Expert E (Dynamics)
    X_dyn_tr = np.nan_to_num(df_mcsm_prot[DYNAMICS_COLS].values.astype(np.float64), nan=0.0)
    X_dyn_bm = np.nan_to_num(df_mcsm_bm[DYNAMICS_COLS].values.astype(np.float64), nan=0.0)
    m_dyn = Ridge(alpha=10.0, random_state=42).fit(X_dyn_tr, y_true_tr)
    corrections["expert_E"] = m_dyn.predict(X_dyn_bm) - y_s41_bm

    # Expert F (Retrieval / Channel B)
    corrections["expert_F"] = p_B_bm

    # Expert G (Stage 35)
    corrections["expert_G"] = df_s41["y_stage35"].values.astype(np.float64) - y_s41_bm

    # Expert H (Stage 36)
    corrections["expert_H"] = df_s41["y_stage36"].values.astype(np.float64) - y_s41_bm

    # Expert I (Stage 39)
    corrections["expert_I"] = df_s39["y_stage39"].values.astype(np.float64) - y_s41_bm

    # Expert J (Stage 40)
    corrections["expert_J"] = df_s41["correction_s40"].values.astype(np.float64)

    # Expert K (Stage 44 PDA)
    corrections["expert_K"] = df_s44["y_pda_mutpred_standalone"].values.astype(np.float64) - y_s41_bm

    # Expert L (Contact Raw CN)
    cn_norm_bm = (X_bm_A[:, 0] - np.mean(X_tr_A[:, 0])) / (np.std(X_tr_A[:, 0]) + 1e-8)
    corrections["expert_L"] = 0.1 * cn_norm_bm

    # Expert M (Contact Linear)
    m_lin = Ridge(alpha=10.0, random_state=42).fit(X_tr_A[:, :1], e41_tr)
    corrections["expert_M"] = m_lin.predict(X_bm_A[:, :1])

    # Expert N (Contact Quad)
    m_quad = Ridge(alpha=100.0, random_state=42).fit(X_tr_quad, e41_tr)
    corrections["expert_N"] = m_quad.predict(X_bm_quad)

    # Assemble benchmark C matrix
    C_bm = np.column_stack([corrections[name] for name in active_names])
    return C_bm, y_s41_bm, df_s41["y_true"].values.astype(np.float64), df_s47["y_stage47"].values.astype(np.float64), df_s41["complex_id"].values


def run_final_benchmark():
    print("=" * 80)
    print("STAGE 52 - STEP 20: FINAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Gate Check
    cfg_path = STAGE52_RESULTS_DIR / "STAGE52_FROZEN_CONFIG.json"
    if not cfg_path.exists():
        raise RuntimeError("FATAL: STAGE52_FROZEN_CONFIG.json not found! Run Step 19 first.")

    with open(cfg_path) as f:
        cfg = json.load(f)

    if not cfg.get("BENCHMARK_FROZEN", False):
        raise RuntimeError("FATAL: BENCHMARK_FROZEN is not True in config!")

    # Verify config hash integrity
    cfg_copy = dict(cfg)
    recorded_hash = cfg_copy.pop("config_hash", "")
    computed_hash = hashlib.sha256(json.dumps(cfg_copy, sort_keys=True).encode("utf-8")).hexdigest()
    if recorded_hash != computed_hash:
        raise RuntimeError(f"FATAL: Config hash mismatch! Expected {recorded_hash}, got {computed_hash}")

    print(f"  [GATE CHECK PASSED] Config SHA256 verified: {recorded_hash[:16]}...")

    # Log benchmark access
    log_benchmark_access(
        script_name="20_final_benchmark.py",
        purpose="Final frozen benchmark evaluation of pre-registered candidate.",
        allowed=True,
        details={"winner": cfg["winning_candidate"]["candidate_id"], "hash": recorded_hash}
    )

    # 2. Build benchmark matrices
    winner = cfg["winning_candidate"]
    expert_set = winner["expert_set"]
    final_weights = [winner["final_weights"][name] for name in expert_set]
    w_vec = np.array(final_weights, dtype=np.float64)

    C_bm, y_s41_bm, y_true_bm, y_s47_bm, complex_ids_bm = build_benchmark_candidate_matrix(expert_set)

    # 3. Compute Stage 52 Benchmark Predictions
    c_s52_bm = C_bm @ w_vec
    y_s52_bm = y_s41_bm + c_s52_bm

    # 4. Metrics
    m52 = compute_metrics(y_true_bm, y_s52_bm)
    m41 = compute_metrics(y_true_bm, y_s41_bm)
    m47 = compute_metrics(y_true_bm, y_s47_bm)

    delta_r2_vs_41 = m52["r2"] - m41["r2"]
    delta_sse_vs_41 = m52["sse"] - m41["sse"]
    delta_r2_vs_47 = m52["r2"] - m47["r2"]
    delta_sse_vs_47 = m52["sse"] - m47["sse"]

    # Save predictions
    df_preds = pd.DataFrame({
        "mutation_id": [f"BM_{cid}_{i}" for i, cid in enumerate(complex_ids_bm)],
        "complex_id": complex_ids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "y_stage47": y_s47_bm,
        "y_stage52": y_s52_bm,
        "correction_s52": c_s52_bm,
        "error_s41": y_true_bm - y_s41_bm,
        "error_s52": y_true_bm - y_s52_bm,
    })

    out_preds_csv = STAGE52_RESULTS_DIR / "STAGE52_PREDICTIONS.csv"
    df_preds.to_csv(out_preds_csv, index=False)

    bench_results = {
        "stage": "Stage52",
        "benchmark_N": BENCHMARK_N,
        "benchmark_complexes": BENCHMARK_N_COMPLEXES,
        "SST": BENCHMARK_SST,
        "stage52_metrics": m52,
        "stage41_metrics": m41,
        "stage47_metrics": m47,
        "comparison_vs_stage41": {
            "delta_r2": delta_r2_vs_41,
            "delta_sse": delta_sse_vs_41,
            "pct_sse_reduction": (delta_sse_vs_41 / m41["sse"]) * 100.0
        },
        "comparison_vs_stage47": {
            "delta_r2": delta_r2_vs_47,
            "delta_sse": delta_sse_vs_47
        },
        "promotion_verdict": (
            "NEW_VALIDATED_CHAMPION" if (m52["r2"] > STAGE47_WORKING_CHAMPION["r2"] and m52["sse"] < STAGE47_WORKING_CHAMPION["sse"])
            else "NO_IMPROVEMENT"
        )
    }

    out_metrics_json = STAGE52_RESULTS_DIR / "stage52_benchmark_metrics.json"
    with open(out_metrics_json, "w") as f:
        json.dump(bench_results, f, indent=2)

    print(f"\n  [SAVED] {out_preds_csv}")
    print(f"  [SAVED] {out_metrics_json}")
    print("\n  " + "=" * 60)
    print("  FROZEN BENCHMARK SCOREBOARD (N=976, SST=1444.0118)")
    print("  " + "=" * 60)
    print(f"  Stage 41 Validated Champion: R2 = {m41['r2']:.6f} | SSE = {m41['sse']:.4f}")
    print(f"  Stage 47 Provisional Ref:    R2 = {m47['r2']:.6f} | SSE = {m47['sse']:.4f}")
    print(f"  Stage 52 Candidate Model:    R2 = {m52['r2']:.6f} | SSE = {m52['sse']:.4f}")
    print(f"  MAE = {m52['mae']:.4f} | RMSE = {m52['rmse']:.4f} | Pearson r = {m52['pearson_r']:.4f}")
    print(f"  Delta R2 vs Stage 41:        {delta_r2_vs_41:+.6f}")
    print(f"  Delta SSE vs Stage 41:       {delta_sse_vs_41:+.4f}")
    print(f"  Delta R2 vs Stage 47:        {delta_r2_vs_47:+.6f}")
    print(f"  Delta SSE vs Stage 47:       {delta_sse_vs_47:+.4f}")
    print(f"  Verdict:                     {bench_results['promotion_verdict']}")
    print("  " + "=" * 60)


if __name__ == "__main__":
    run_final_benchmark()
