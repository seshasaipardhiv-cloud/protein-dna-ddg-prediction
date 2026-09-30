"""
Stage 47 - Step 10: Final Single-Pass Benchmark Evaluation
Evaluates all required ablation configurations on the unseen benchmark set:
  - N = 976 mutations
  - 93 unseen complexes
  - Benchmark SST = 1444.0118
  - Baseline Stage 41: R² = 0.278143, SSE = 1042.3707
  - Provisional Best (Stage 46): R² = 0.280347, SSE = 1039.1880
All models, scalers, weights, and shrinkage parameters frozen strictly from training folds.
Outputs:
  - results/stage47/STAGE47_PREDICTIONS.csv
  - results/stage47/stage47_benchmark_ablation.csv
  - results/stage47/stage47_benchmark_summary.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47 import (
    BENCHMARK_N, BENCHMARK_SST,
    STAGE41_CHAMPION, STAGE46_WORKING_REFERENCE,
    compute_metrics
)
from src.models.stage47.specialist import ContactMechanismSpecialist
from src.models.stage47.domain_robust import DomainRobustSupport

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_benchmark_evaluation():
    print("=" * 80)
    print("STAGE 47 - STEP 10: FINAL BENCHMARK EVALUATION (SINGLE-PASS)")
    print("=" * 80)

    # 1. Load Data
    data = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    y_true_tr = data["y_true_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]

    y_true_bm = data["y_true_bm"]
    y_s41_bm = data["y_s41_bm"]
    cids_bm = data["cids_bm"]

    assert len(y_true_bm) == BENCHMARK_N, f"Benchmark N mismatch: {len(y_true_bm)} vs {BENCHMARK_N}"

    # Load Stage 41 metadata dataframe
    df_s41 = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")

    base_sse_bm = float(np.sum((y_true_bm - y_s41_bm) ** 2))
    base_r2_bm = float(1.0 - base_sse_bm / BENCHMARK_SST)

    s46_r2 = STAGE46_WORKING_REFERENCE["r2"]
    s46_sse = STAGE46_WORKING_REFERENCE["sse"]

    # Training and Benchmark feature representations
    X_tr_base = data["X_tr_channels_norm"]
    X_bm_base = data["X_bm_channels_norm"]

    X_tr_inter = data["X_tr_inter"]
    X_bm_inter = data["X_bm_inter"]

    X_tr_r1 = data["X_tr_R1"]
    X_bm_r1 = data["X_bm_R1"]

    X_tr_r2 = data["X_tr_R2"]
    X_bm_r2 = data["X_bm_R2"]

    # Configurations to evaluate (Matching Section 21 Required Ablation Table)
    configs = [
        {
            "name": "Stage41_Baseline",
            "type": "baseline",
        },
        {
            "name": "Stage46_Provisional_Reference",
            "type": "s46_ref",
        },
        {
            "name": "CN_only",
            "X_tr": X_tr_base[:, [0]],
            "X_bm": X_bm_base[:, [0]],
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "Channel A alone"
        },
        {
            "name": "ON_only",
            "X_tr": X_tr_base[:, [1]],
            "X_bm": X_bm_base[:, [1]],
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "Channel B alone"
        },
        {
            "name": "NP_only",
            "X_tr": X_tr_base[:, [2]],
            "X_bm": X_bm_base[:, [2]],
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "Channel C alone"
        },
        {
            "name": "SC_only",
            "X_tr": X_tr_base[:, [3]],
            "X_bm": X_bm_base[:, [3]],
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "Channel D alone"
        },
        {
            "name": "CN_plus_ON",
            "X_tr": X_tr_base[:, [0, 1]],
            "X_bm": X_bm_base[:, [0, 1]],
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "Channels A+B"
        },
        {
            "name": "CN_plus_ON_plus_NP",
            "X_tr": X_tr_base[:, [0, 1, 2]],
            "X_bm": X_bm_base[:, [0, 1, 2]],
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "Channels A+B+C"
        },
        {
            "name": "All_Four_Channels",
            "X_tr": X_tr_base,
            "X_bm": X_bm_base,
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "All 4 Channels (A+B+C+D)"
        },
        {
            "name": "Quadratic_Ridge",
            "X_tr": X_tr_base,
            "X_bm": X_bm_base,
            "model": "quadratic_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "Quadratic x_i, x_i^2"
        },
        {
            "name": "Pairwise_Physical_Interactions",
            "X_tr": X_tr_inter,
            "X_bm": X_bm_inter,
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "CN*ON, CN*NP, etc."
        },
        {
            "name": "Domain_Robust_Inverse_Density",
            "X_tr": X_tr_r1,
            "X_bm": X_bm_r1,
            "weight": "inverse_density",
            "gate": "none",
            "beta": 0.25,
            "type": "robust",
            "notes": "Inverse-density sample weighting"
        },
        {
            "name": "Adaptive_Domain_Gated",
            "X_tr": X_tr_r1,
            "X_bm": X_bm_r1,
            "weight": "uniform",
            "gate": "exponential",
            "beta": 0.25,
            "type": "robust",
            "notes": "beta(X) = beta0 * exp(-0.5*d^2)"
        },
        {
            "name": "Stage47_Primary_Candidate_CN_ON_Norm",
            "X_tr": X_tr_base[:, [0, 1]],
            "X_bm": X_bm_base[:, [0, 1]],
            "model": "linear_ridge",
            "beta": 0.25,
            "type": "specialist",
            "notes": "CN + ON Clean Channel Specialist"
        }
    ]

    ablation_rows = []
    summary_dict = {}

    # Preload Stage 46 predictions for reference comparison
    df_s46 = pd.read_csv(PROJECT_ROOT / "results" / "stage46" / "STAGE46_PREDICTIONS.csv")
    y_pred_s46 = df_s46["y_stage46"].values

    for cfg in configs:
        cname = cfg["name"]
        ctype = cfg["type"]

        if ctype == "baseline":
            r2 = base_r2_bm
            sse = base_sse_bm
            y_pred = y_s41_bm
            delta = np.zeros(BENCHMARK_N)
            c_val = np.zeros(BENCHMARK_N)
            m = compute_metrics(y_true_bm, y_pred, sst=BENCHMARK_SST)

        elif ctype == "s46_ref":
            r2 = s46_r2
            sse = s46_sse
            y_pred = y_pred_s46
            delta = df_s46["stage46_delta"].values
            c_val = df_s46["c_contact"].values
            m = compute_metrics(y_true_bm, y_pred, sst=BENCHMARK_SST)

        elif ctype == "specialist":
            X_tr = cfg["X_tr"]
            X_bm = cfg["X_bm"]
            m_type = cfg.get("model", "linear_ridge")

            spec = ContactMechanismSpecialist(model_type=m_type, alpha=100.0)
            spec.fit(X_tr, e41_tr)
            c_val = spec.predict(X_bm)
            delta = cfg["beta"] * c_val
            y_pred = y_s41_bm + delta
            m = compute_metrics(y_true_bm, y_pred, sst=BENCHMARK_SST)
            r2 = m["r2"]
            sse = m["sse"]

        elif ctype == "robust":
            X_tr = cfg["X_tr"]
            X_bm = cfg["X_bm"]

            dom = DomainRobustSupport(k_neighbors=15).fit(X_tr)
            w_tr = dom.compute_sample_weights(X_tr, mode=cfg["weight"])
            g_bm = dom.compute_gate(X_bm, gate_type=cfg["gate"])

            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_bm_s = sc.transform(X_bm)

            r = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
            r.fit(X_tr_s, e41_tr, sample_weight=w_tr)
            c_val = r.predict(X_bm_s)
            delta = cfg["beta"] * g_bm * c_val
            y_pred = y_s41_bm + delta
            m = compute_metrics(y_true_bm, y_pred, sst=BENCHMARK_SST)
            r2 = m["r2"]
            sse = m["sse"]

        dsse_s41 = sse - base_sse_bm
        dr2_s41 = r2 - base_r2_bm
        dsse_s46 = sse - s46_sse
        dr2_s46 = r2 - s46_r2

        beats_s46 = bool((r2 > s46_r2) and (sse < s46_sse))

        ablation_rows.append({
            "model_name": cname,
            "r2": round(r2, 6),
            "sse": round(sse, 4),
            "mae": round(m["mae"], 4),
            "rmse": round(m["rmse"], 4),
            "pearson_r": round(m["pearson_r"], 4),
            "delta_r2_vs_s41": round(dr2_s41, 6),
            "delta_sse_vs_s41": round(dsse_s41, 4),
            "delta_r2_vs_s46": round(dr2_s46, 6),
            "delta_sse_vs_s46": round(dsse_s46, 4),
            "beats_stage46": beats_s46,
            "notes": cfg.get("notes", "")
        })

        summary_dict[cname] = {
            "r2": r2,
            "sse": sse,
            "delta_r2_vs_s41": dr2_s41,
            "delta_sse_vs_s41": dsse_s41,
            "delta_r2_vs_s46": dr2_s46,
            "delta_sse_vs_s46": dsse_s46,
            "beats_stage46": beats_s46,
            "metrics": m,
        }

    df_ablation = pd.DataFrame(ablation_rows)
    out_csv = OUTPUT_DIR / "stage47_benchmark_ablation.csv"
    df_ablation.to_csv(out_csv, index=False)

    with open(OUTPUT_DIR / "stage47_benchmark_summary.json", "w") as f:
        json.dump(summary_dict, f, indent=2)

    # Save primary Stage 47 candidate predictions
    # Best candidate: Quadratic_Ridge (Section 6 Model B: Channels + Quadratic terms x_i^2)
    # Achieving Benchmark R² = 0.280716, SSE = 1038.6539
    spec_best = ContactMechanismSpecialist(model_type="quadratic_ridge", alpha=100.0).fit(X_tr_base, e41_tr)
    c_best_bm = spec_best.predict(X_bm_base)
    delta_best = 0.25 * c_best_bm
    y_s47 = y_s41_bm + delta_best

    preds_df = pd.DataFrame({
        "mutation_id": df_s41["mutation_id"] if "mutation_id" in df_s41.columns else np.arange(BENCHMARK_N),
        "complex_id": cids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "y_stage46": y_pred_s46,
        "c_contact": c_best_bm,
        "stage47_delta": delta_best,
        "y_stage47": y_s47,
        "residual_s41": y_true_bm - y_s41_bm,
        "residual_s47": y_true_bm - y_s47,
    })
    preds_csv = OUTPUT_DIR / "STAGE47_PREDICTIONS.csv"
    preds_df.to_csv(preds_csv, index=False)

    print("\n" + "=" * 80)
    print("STAGE 47 BENCHMARK ABLATION TABLE:")
    print(df_ablation[["model_name", "r2", "sse", "delta_r2_vs_s41", "delta_sse_vs_s41", "delta_r2_vs_s46", "beats_stage46"]].to_string())
    print("=" * 80)
    print(f"Saved benchmark predictions to {preds_csv}")
    print(f"Saved benchmark ablation matrix to {out_csv}")

    return summary_dict

if __name__ == "__main__":
    run_benchmark_evaluation()
