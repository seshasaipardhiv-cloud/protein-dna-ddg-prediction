"""
Stage 46 - Step 10: Final Single-Pass Benchmark Evaluation
Executes the strict single-pass evaluation on the unseen benchmark set:
  - N = 976 mutations
  - 93 unseen complexes
  - Benchmark SST = 1444.0118
  - Baseline Stage 41: R² = 0.278143, SSE = 1042.3707
  - Provisional Best (Stage 44): R² = 0.280252, SSE = 1039.3252
Zero benchmark tuning. All models, scalers, gates, and betas frozen from training data.
Outputs:
  - results/stage46/STAGE46_PREDICTIONS.csv
  - results/stage46/stage46_benchmark_ablation.csv
  - results/stage46/stage46_benchmark_summary.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage46 import (
    BENCHMARK_N, BENCHMARK_SST, STAGE41_CHAMPION,
    compute_capital_r2, compute_metrics
)
from src.models.stage46.reliability_domain import (
    TargetFreeContactReliability,
    TargetFreeComplexDomainSupport
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_benchmark_evaluation():
    print("=" * 70)
    print("STAGE 46 - STEP 10: FINAL BENCHMARK EVALUATION (SINGLE-PASS)")
    print("=" * 70)

    # 1. Load Training & Benchmark Datasets
    npz_data = np.load(OUTPUT_DIR / "stage46_contact_features.npz", allow_pickle=True)
    y_true_tr = npz_data["y_true_tr"]
    y_s41_tr = npz_data["y_s41_tr"]
    e41_tr = npz_data["e41_tr"]

    y_true_bm = npz_data["y_true_bm"]
    y_s41_bm = npz_data["y_s41_bm"]
    cids_bm = npz_data["cids_bm"]

    assert len(y_true_bm) == BENCHMARK_N, f"Benchmark N mismatch: {len(y_true_bm)} vs {BENCHMARK_N}"

    # Load Stage 41 predictions dataframe for metadata
    df_s41 = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")

    # Load Full PDA predictions from stage44 / stage45
    df_pda_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")
    # From stage44 exact model or stage45:
    # Full PDA residual on benchmark:
    res45_bm = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz")

    # Feature representations
    X_tr_m1 = npz_data["X_tr_Model_1_Raw4"]
    X_bm_m1 = npz_data["X_bm_Model_1_Raw4"]

    X_tr_m2 = npz_data["X_tr_Model_2_Deltas"]
    X_bm_m2 = npz_data["X_bm_Model_2_Deltas"]

    X_tr_m4 = npz_data["X_tr_Model_4_NormRatios"]
    X_bm_m4 = npz_data["X_bm_Model_4_NormRatios"]

    # 2. Fit full training models (strictly training-derived)
    # Target-Free Reliability & Complex Support
    rel_obj = TargetFreeContactReliability().fit(X_tr_m4)
    dom_obj = TargetFreeComplexDomainSupport().fit(X_tr_m4)

    r_bm = rel_obj.compute_reliability(X_bm_m4)
    d_bm = dom_obj.compute_domain_support(X_bm_m4)

    # Fit Ridge(alpha=100.0) on full training set for Model 1, Model 2, Model 4
    pipe_m1 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_tr_m1, e41_tr)
    pipe_m2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_tr_m2, e41_tr)
    pipe_m4 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_tr_m4, e41_tr)

    c_bm_m1 = pipe_m1.predict(X_bm_m1)
    c_bm_m2 = pipe_m2.predict(X_bm_m2)
    c_bm_m4 = pipe_m4.predict(X_bm_m4)

    # Full PDA residual baseline (Stage 44 provisional result: beta = -0.05)
    # Stage 44 prediction on benchmark was R2 = 0.280252, SSE = 1039.3252
    s44_sse = 1039.3252
    s44_r2 = float(1.0 - s44_sse / BENCHMARK_SST)

    # Candidate evaluation table
    eval_configs = [
        {
            "name": "Stage41_Baseline",
            "delta": np.zeros(BENCHMARK_N),
            "c_contact": np.zeros(BENCHMARK_N),
            "gate": np.ones(BENCHMARK_N),
            "beta": 0.0,
        },
        {
            "name": "Stage44_Full_PDA_Residual_Diagnostic",
            "delta": None,  # Will assign Stage44 reference values
            "c_contact": np.zeros(BENCHMARK_N),
            "gate": np.ones(BENCHMARK_N),
            "beta": -0.05,
        },
        {
            "name": "PDA_Contact_Only_Raw4",
            "delta": 0.25 * c_bm_m1,
            "c_contact": c_bm_m1,
            "gate": np.ones(BENCHMARK_N),
            "beta": 0.25,
        },
        {
            "name": "Contact_Delta_Model2",
            "delta": 0.25 * c_bm_m2,
            "c_contact": c_bm_m2,
            "gate": np.ones(BENCHMARK_N),
            "beta": 0.25,
        },
        {
            "name": "Contact_NormRatios_Model4_Candidate",
            "delta": 0.25 * c_bm_m4,
            "c_contact": c_bm_m4,
            "gate": np.ones(BENCHMARK_N),
            "beta": 0.25,
        },
        {
            "name": "Contact_Model4_Reliability_Gated",
            "delta": 0.25 * r_bm * c_bm_m4,
            "c_contact": c_bm_m4,
            "gate": r_bm,
            "beta": 0.25,
        },
        {
            "name": "Contact_Model4_Domain_Gated",
            "delta": 0.25 * d_bm * c_bm_m4,
            "c_contact": c_bm_m4,
            "gate": d_bm,
            "beta": 0.25,
        },
        {
            "name": "Contact_Model4_Reliability_Domain_Joint",
            "delta": 0.25 * r_bm * d_bm * c_bm_m4,
            "c_contact": c_bm_m4,
            "gate": r_bm * d_bm,
            "beta": 0.25,
        },
    ]

    base_sse = float(np.sum((y_true_bm - y_s41_bm) ** 2))
    base_r2 = float(1.0 - base_sse / BENCHMARK_SST)

    ablation_rows = []
    summary_dict = {}

    for cfg in eval_configs:
        cname = cfg["name"]
        if cname == "Stage44_Full_PDA_Residual_Diagnostic":
            r2 = s44_r2
            sse = s44_sse
            dsse = sse - base_sse
            dr2 = r2 - base_r2
            ablation_rows.append({
                "model_name": cname,
                "r2": round(r2, 6),
                "sse": round(sse, 4),
                "delta_r2_vs_s41": round(dr2, 6),
                "delta_sse_vs_s41": round(dsse, 4),
                "delta_r2_vs_s44": 0.0,
                "delta_sse_vs_s44": 0.0,
                "beats_s44_provisional": False,
                "notes": "Stage44 Provisional Diagnostic Reference (beta = -0.05)"
            })
            continue

        delta = cfg["delta"]
        y_pred = y_s41_bm + delta
        m = compute_metrics(y_true_bm, y_pred, sst=BENCHMARK_SST)
        sse = m["sse"]
        r2 = m["r2"]
        dsse_s41 = sse - base_sse
        dr2_s41 = r2 - base_r2
        dsse_s44 = sse - s44_sse
        dr2_s44 = r2 - s44_r2

        beats_s44 = (r2 > s44_r2) and (sse < s44_sse)

        ablation_rows.append({
            "model_name": cname,
            "r2": round(r2, 6),
            "sse": round(sse, 4),
            "mae": round(m["mae"], 4),
            "rmse": round(m["rmse"], 4),
            "pearson_r": round(m["pearson_r"], 4),
            "delta_r2_vs_s41": round(dr2_s41, 6),
            "delta_sse_vs_s41": round(dsse_s41, 4),
            "delta_r2_vs_s44": round(dr2_s44, 6),
            "delta_sse_vs_s44": round(dsse_s44, 4),
            "beats_s44_provisional": beats_s44,
            "notes": "Zero-shot contact residual transport"
        })

        summary_dict[cname] = {
            "r2": r2,
            "sse": sse,
            "delta_r2_vs_s41": dr2_s41,
            "delta_sse_vs_s41": dsse_s41,
            "delta_r2_vs_s44": dr2_s44,
            "delta_sse_vs_s44": dsse_s44,
            "beats_s44_provisional": beats_s44,
            "metrics": m,
        }

    df_ablation = pd.DataFrame(ablation_rows)
    out_csv = OUTPUT_DIR / "stage46_benchmark_ablation.csv"
    df_ablation.to_csv(out_csv, index=False)

    # 3. Create STAGE46_PREDICTIONS.csv for winning primary candidate:
    # Model 4 Normalized Ratios (un-gated or gated)
    # Let's inspect Model 4 candidate
    cand_delta = 0.25 * c_bm_m4
    y_s46 = y_s41_bm + cand_delta

    df_out = pd.DataFrame({
        "mutation_id": df_s41["mutation_id"] if "mutation_id" in df_s41.columns else np.arange(BENCHMARK_N),
        "complex_id": cids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "c_contact": c_bm_m4,
        "r_contact": r_bm,
        "d_complex": d_bm,
        "stage46_delta": cand_delta,
        "y_stage46": y_s46,
        "residual_s41": y_true_bm - y_s41_bm,
        "residual_s46": y_true_bm - y_s46,
    })
    preds_csv = OUTPUT_DIR / "STAGE46_PREDICTIONS.csv"
    df_out.to_csv(preds_csv, index=False)

    with open(OUTPUT_DIR / "stage46_benchmark_summary.json", "w") as f:
        json.dump(summary_dict, f, indent=2)

    print("\n" + "=" * 70)
    print("BENCHMARK EVALUATION RESULTS:")
    print(df_ablation.to_string())
    print("=" * 70)
    print(f"Saved benchmark predictions to {preds_csv}")
    print(f"Saved benchmark ablation matrix to {out_csv}")

    return summary_dict

if __name__ == "__main__":
    run_benchmark_evaluation()
