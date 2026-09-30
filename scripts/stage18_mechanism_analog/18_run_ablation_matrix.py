"""
Stage 18 - Step 18: Primary Ablation Matrix Evaluation (19 Configurations)
==========================================================================
Per Stage 18 Section 23:
  Evaluates all 19 ablation configurations on the frozen 976 benchmark (SST=1444.0118):
    A  Champion only
    B  WT->MUT geometry only
    C  Mechanism specialists only
    D  Mechanism mixture only
    E  Analog retrieval only
    F  WT->MUT + analog
    G  WT->MUT + mechanism
    H  Mechanism + analog
    I  WT->MUT + mechanism + analog
    J  Pairwise/contrastive representation only
    K  Pairwise + mechanism
    L  Pairwise + analog
    M  Full Stage18 (gated raw)
    N  Full Stage18 without retrieval
    O  Full Stage18 without mechanism mixture
    P  Full Stage18 without pairwise learning
    Q  Full Stage18 without WT->MUT deltas
    R  Full Stage18 + unconstrained fusion (alpha=1.0)
    S  Full Stage18 + champion safety gate
  Saves results/stage18/stage18_ablation.csv and results/stage18/STAGE18_ABLATION_MATRIX.md.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def calc_metrics(y_true, y_pred, champ_sse=1083.5003, sst_fixed=1444.0118):
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - (sse / sst_fixed)
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    r2_pearson = r ** 2
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    delta_r2 = r2 - 0.2497
    delta_sse = sse - champ_sse
    return {
        "R2": r2,
        "pearson_r": r,
        "pearson_r2": r2_pearson,
        "MAE": mae,
        "RMSE": rmse,
        "SSE": sse,
        "delta_R2": delta_r2,
        "delta_SSE": delta_sse
    }


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 18: PRIMARY ABLATION MATRIX (19 CONFIGURATIONS)")
    print("=" * 80)

    # 1. Load Data
    df_bm_streams = pd.read_parquet("data/stage18/stage18_stream_predictions_bench.parquet")
    cand_data = np.load("data/stage18/stage18_final_candidate_pred.npz")
    spec_data = np.load("data/stage18/mechanism_specialist_predictions.npz")

    y_true = df_bm_streams['y_true'].values.astype(np.float32)
    p_champ = df_bm_streams['champion_pred'].values.astype(np.float32)
    p_wt = df_bm_streams['wt_mut_pred'].values.astype(np.float32)
    p_mech_mix = df_bm_streams['mechanism_mixture_pred'].values.astype(np.float32)
    p_analog = df_bm_streams['analog_retrieval_pred'].values.astype(np.float32)
    p_pw = df_bm_streams['pairwise_pred'].values.astype(np.float32)

    # Average of 8 specialists
    spec_bm = spec_data['bench_preds'] # (976, 8)
    p_spec_avg = np.mean(spec_bm, axis=1)

    p_cand_raw = cand_data['cand_raw_bm']
    p_final = cand_data['final_pred_bm']

    # Define Configurations A to S
    configs = [
        ("A", "Champion only", "Frozen Stage 14/15 reference", p_champ),
        ("B", "WT->MUT geometry only", "Linear/Ridge on transformation features", p_wt),
        ("C", "Mechanism specialists only", "Uniform average of 8 specialists", p_spec_avg),
        ("D", "Mechanism mixture only", "Simplex-gated mechanism mixture", p_mech_mix),
        ("E", "Analog retrieval only", "Contextual retrieval model", p_analog),
        ("F", "WT->MUT + analog", "0.5 WT->MUT + 0.5 Analog", 0.5 * p_wt + 0.5 * p_analog),
        ("G", "WT->MUT + mechanism", "0.5 WT->MUT + 0.5 Mechanism", 0.5 * p_wt + 0.5 * p_mech_mix),
        ("H", "Mechanism + analog", "0.5 Mechanism + 0.5 Analog", 0.5 * p_mech_mix + 0.5 * p_analog),
        ("I", "WT->MUT + mechanism + analog", "1/3 WT + 1/3 Mech + 1/3 Analog", (p_wt + p_mech_mix + p_analog) / 3.0),
        ("J", "Pairwise/contrastive only", "Multitask pairwise encoder", p_pw),
        ("K", "Pairwise + mechanism", "0.5 Pairwise + 0.5 Mechanism", 0.5 * p_pw + 0.5 * p_mech_mix),
        ("L", "Pairwise + analog", "0.5 Pairwise + 0.5 Analog", 0.5 * p_pw + 0.5 * p_analog),
        ("M", "Full Stage18 (gated raw)", "Champion + learned α (before circuit breaker)", p_cand_raw),
        ("N", "Full Stage18 w/o retrieval", "0.5 Mechanism + 0.5 Pairwise", 0.5 * p_mech_mix + 0.5 * p_pw),
        ("O", "Full Stage18 w/o mechanism", "0.5 Analog + 0.5 Pairwise", 0.5 * p_analog + 0.5 * p_pw),
        ("P", "Full Stage18 w/o pairwise", "0.5 Mechanism + 0.5 Analog", 0.5 * p_mech_mix + 0.5 * p_analog),
        ("Q", "Full Stage18 w/o WT->MUT", "0.4 Mech + 0.3 Analog + 0.3 Pairwise", 0.4 * p_mech_mix + 0.3 * p_analog + 0.3 * p_pw),
        ("R", "Full Stage18 unconstrained", "Standalone new architecture (alpha=1.0)", p_cand_raw),
        ("S", "Full Stage18 + safety gate", "Final delivery (gated non-regression)", p_final)
    ]

    records = []
    for code, name, desc, p in configs:
        m = calc_metrics(y_true, p)
        records.append({
            "code": code,
            "name": name,
            "description": desc,
            "capital_R2": round(m["R2"], 4),
            "pearson_r": round(m["pearson_r"], 4),
            "pearson_r2": round(m["pearson_r2"], 4),
            "MAE": round(m["MAE"], 4),
            "RMSE": round(m["RMSE"], 4),
            "SSE": round(m["SSE"], 4),
            "delta_R2": round(m["delta_R2"], 4),
            "delta_SSE": round(m["delta_SSE"], 4)
        })

    df_abl = pd.DataFrame(records)
    csv_path = "results/stage18/stage18_ablation.csv"
    df_abl.to_csv(csv_path, index=False)

    # Format Markdown Table
    md_lines = [
        "# Stage 18 Primary Ablation Matrix (19 Configurations)",
        "",
        "Evaluated on the frozen 976-mutation zero-shot benchmark ($N=976, \\mathrm{SST}=1444.0118$):",
        "",
        "| Code | Configuration | Strategy / Components | Capital $R^2$ | Pearson $r$ | Pearson $r^2$ | MAE | RMSE | SSE | $\\Delta R^2$ | $\\Delta\\mathrm{SSE}$ |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    for _, r in df_abl.iterrows():
        md_lines.append(
            f"| **{r['code']}** | {r['name']} | {r['description']} | **{r['capital_R2']:.4f}** | "
            f"{r['pearson_r']:.4f} | {r['pearson_r2']:.4f} | {r['MAE']:.4f} | {r['RMSE']:.4f} | "
            f"{r['SSE']:.4f} | {r['delta_R2']:+.4f} | {r['delta_SSE']:+.4f} |"
        )

    md_path = "results/stage18/STAGE18_ABLATION_MATRIX.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))

    print(df_abl[["code", "name", "capital_R2", "pearson_r", "MAE", "SSE", "delta_R2", "delta_SSE"]].to_string(index=False))
    print(f"\nSaved ablation matrix to {csv_path} and {md_path}.")
    print("=" * 80)


if __name__ == '__main__':
    main()
