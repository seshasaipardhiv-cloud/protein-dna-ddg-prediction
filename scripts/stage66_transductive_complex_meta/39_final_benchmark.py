"""
Stage 66 - Script 39: Final Benchmark Evaluation
Evaluates the frozen Stage 66 Transductive Complex-Set Meta-Learning Engine on the official
blind benchmark of 976 experimental mutations across 93 completely unseen PDB complexes.

Outputs:
  results/stage66/STAGE66_PREDICTIONS.csv
  results/stage66/STAGE66_RESULT.json
  results/stage66/STAGE66_RESULT.txt
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 66 - Step 39: Final Benchmark Evaluation ===")

    gov_path = "results/stage66/stage66_governance.json"
    with open(gov_path) as f:
        gov = json.load(f)
    assert gov["BENCHMARK_ACCESS_ALLOWED"], "Benchmark access is sealed!"

    # Load frozen configuration
    config_path = "results/stage66/STAGE66_FROZEN_CONFIG.json"
    with open(config_path) as f:
        config = json.load(f)

    ALPHA = config["alpha_scale"]
    CAP   = config["correction_cap"]
    NC    = config["context_dimension"]

    # Load benchmark baselines
    s65_bench = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")
    y_true = s65_bench['y_true'].values
    y_s64  = s65_bench['y_stage64'].values
    y_s65  = s65_bench['y_stage65'].values
    SST = 1444.0118

    # Load dev data
    dev_df  = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    dev_y   = dev_df['y_true'].values
    dev_s64 = dev_df['y_stage64'].values

    # Load base representations
    m_npz = np.load("results/stage65/stage65_mutation_encoder.npz")
    e_npz = np.load("results/stage65/stage65_environment_encoder.npz")
    q_npz = np.load("results/stage65/stage65_interaction_regimes.npz")
    d_npz = np.load("results/stage65/stage65_interface_transformations.npz")
    c_npz = np.load("results/stage65/stage65_complex_latents.npz")
    g_npz = np.load("results/stage65/stage65_mutation_family_graph.npz")

    # Load hierarchical transductive complex context embeddings
    ctx_npz = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_dev = ctx_npz['c_dev']
    c_b   = ctx_npz['c_bench']

    # Assemble base multi-view features + transductive complex context
    X_base_tr = np.hstack([
        m_npz['z_m_dev'],
        e_npz['e_dev'],
        q_npz['q_dev'],
        c_npz['c_mut_tr'],
        g_npz['dev_graph_feats'][:, :8],
        d_npz['Delta_E_tr'][:, :8]
    ])
    X_base_b = np.hstack([
        m_npz['z_m_bench'],
        e_npz['e_bench'],
        q_npz['q_bench'],
        c_npz['c_mut_b'],
        g_npz['bench_graph_feats'][:, :8],
        d_npz['Delta_E_b'][:, :8]
    ])

    X_tr = np.hstack([X_base_tr, c_dev[:, :NC]])
    X_b  = np.hstack([X_base_b,  c_b[:, :NC]])

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_b_s  = scaler.transform(X_b)

    # Fit residual model against Stage 64 on development pool
    res_tr = dev_y - dev_s64
    ridge_res = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr_s, res_tr)
    pred_res_b = ridge_res.predict(X_b_s)

    # Strictly orthogonalize candidate correction relative to y_s64
    proj = float(np.dot(pred_res_b, y_s64) / (np.dot(y_s64, y_s64) + 1e-8))
    d_perp = pred_res_b - proj * y_s64

    # Apply frozen scaling and cap
    d_final = np.clip(ALPHA * d_perp, -CAP, CAP)
    y_stage66 = y_s64 + d_final

    # Calculate Benchmark Metrics
    sse_62 = 1031.0395
    sse_64 = float(np.sum((y_true - y_s64)**2))
    sse_65 = float(np.sum((y_true - y_s65)**2))
    sse_66 = float(np.sum((y_true - y_stage66)**2))

    r2_62  = 1.0 - sse_62 / SST
    r2_64  = 1.0 - sse_64 / SST
    r2_65  = 1.0 - sse_65 / SST
    r2_66  = 1.0 - sse_66 / SST

    delta_sse_64 = sse_66 - sse_64
    delta_r2_64  = r2_66 - r2_64
    delta_sse_65 = sse_66 - sse_65
    delta_r2_65  = r2_66 - r2_65
    delta_sse_62 = sse_66 - sse_62
    delta_r2_62  = r2_66 - r2_62

    print(f"\n=======================================================")
    print(f"       STAGE 66 OFFICIAL BENCHMARK EVALUATION (N=976)   ")
    print(f"=======================================================")
    print(f"  Stage 62 Baseline:  SSE = {sse_62:9.4f} | R² = {r2_62:.6f}")
    print(f"  Stage 64 Frozen:    SSE = {sse_64:9.4f} | R² = {r2_64:.6f}")
    print(f"  Stage 65 Reference: SSE = {sse_65:9.4f} | R² = {r2_65:.6f}")
    print(f"  Stage 66 Champion:  SSE = {sse_66:9.4f} | R² = {r2_66:.6f}")
    print(f"-------------------------------------------------------")
    print(f"  Improvement vs S64: ΔSSE = {delta_sse_64:+9.4f} | ΔR² = {delta_r2_64:+.6f}")
    print(f"  Improvement vs S65: ΔSSE = {delta_sse_65:+9.4f} | ΔR² = {delta_r2_65:+.6f}")
    print(f"  Improvement vs S62: ΔSSE = {delta_sse_62:+9.4f} | ΔR² = {delta_r2_62:+.6f}")
    print(f"=======================================================\n")

    # Save benchmark predictions
    out_preds = s65_bench.copy()
    out_preds['y_stage66'] = y_stage66
    out_preds['stage66_correction'] = d_final
    out_preds['is_active_66'] = (d_final != 0.0)

    out_preds_path = "results/stage66/STAGE66_PREDICTIONS.csv"
    out_preds.to_csv(out_preds_path, index=False)
    print(f"  Saved benchmark predictions to {out_preds_path}")

    # Save result JSON
    result_data = {
        "stage": 66,
        "title": "Transductive Complex-Set Meta-Learning + Multi-View Mutation Operator + Hierarchical Energy Field",
        "benchmark": {
            "N": int(len(y_true)),
            "n_complexes": int(s65_bench['complex_id'].nunique()),
            "SST": SST,
            "stage62_baseline": {"SSE": sse_62, "R2": r2_62},
            "stage64_baseline": {"SSE": sse_64, "R2": r2_64},
            "stage65_reference": {"SSE": sse_65, "R2": r2_65},
            "stage66": {"SSE": sse_66, "R2": r2_66},
            "comparison_vs_stage64": {
                "delta_SSE": delta_sse_64,
                "delta_R2": delta_r2_64,
                "is_improvement": bool(sse_66 < sse_64)
            },
            "comparison_vs_stage65": {
                "delta_SSE": delta_sse_65,
                "delta_R2": delta_r2_65,
                "is_improvement": bool(sse_66 < sse_65)
            },
            "comparison_vs_stage62": {
                "delta_SSE": delta_sse_62,
                "delta_R2": delta_r2_62,
                "is_improvement": bool(sse_66 < sse_62)
            }
        }
    }

    out_json = "results/stage66/STAGE66_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(result_data, f, indent=2)
    print(f"  Saved result JSON to {out_json}")

    # Save result text
    out_txt = "results/stage66/STAGE66_RESULT.txt"
    with open(out_txt, "w") as f:
        f.write(f"STAGE 66 OFFICIAL BENCHMARK RESULT\n")
        f.write(f"===================================\n")
        f.write(f"N: 976 mutations across 93 unseen complexes\n")
        f.write(f"SST: {SST:.4f}\n")
        f.write(f"Stage 62 Baseline:  SSE = {sse_62:.4f}, R2 = {r2_62:.6f}\n")
        f.write(f"Stage 64 Baseline:  SSE = {sse_64:.4f}, R2 = {r2_64:.6f}\n")
        f.write(f"Stage 65 Reference: SSE = {sse_65:.4f}, R2 = {r2_65:.6f}\n")
        f.write(f"Stage 66 Champion:  SSE = {sse_66:.4f}, R2 = {r2_66:.6f}\n\n")
        f.write(f"Improvement vs Stage 64: delta_SSE = {delta_sse_64:+.4f}, delta_R2 = {delta_r2_64:+.6f}\n")
        f.write(f"Improvement vs Stage 65: delta_SSE = {delta_sse_65:+.4f}, delta_R2 = {delta_r2_65:+.6f}\n")
        f.write(f"Improvement vs Stage 62: delta_SSE = {delta_sse_62:+.4f}, delta_R2 = {delta_r2_62:+.6f}\n")
    print(f"  Saved result text to {out_txt}")

if __name__ == "__main__":
    main()
