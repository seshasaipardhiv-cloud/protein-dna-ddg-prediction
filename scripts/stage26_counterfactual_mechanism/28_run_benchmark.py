"""
Stage 26 - Step 28: Run Official Frozen Benchmark Evaluation
============================================================
Evaluates Stage 26 raw predictions and all required ablations on the frozen benchmark:
  N = 976, SST = 1444.0118, 93 unseen complexes.
Applies Stage26SafetyGate:
  Promotion strictly requires R² > 0.257947 and SSE < 1071.5330.
Outputs:
  - results/stage26/STAGE26_RESULT.txt
  - results/stage26/STAGE26_PREDICTIONS.csv
  - results/stage26/STAGE26_ABLATION_MATRIX.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.safety_gate import Stage26SafetyGate

def run_benchmark():
    print("=" * 80)
    print("STAGE 26 - STEP 28: RUN OFFICIAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    # 1. Load predictions and labels
    pred_data = np.load("data/stage26/stage26_final_predictions.npz")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = pred_data['y_true']
    y_stage25 = pred_data['y_stage25']
    y_cand_raw = pred_data['y_cand_raw']
    sst = 1444.0118

    # 2. Safety Gate evaluation
    gate = Stage26SafetyGate(champ_r2=0.257947, champ_sse=1071.5330, sst=sst)
    result = gate.evaluate(y_true, y_cand_raw, y_stage25)

    cand = result['candidate_raw']
    champ = result['working_champion']
    verdict = result['verdict']

    print(f"Benchmark Results (N={len(y_true)}, SST={sst:.4f}):")
    print(f"  Working Champion (Stage 25) : R²={champ['r2']:.6f}, SSE={champ['sse']:.4f}, r={champ['r']:.4f}, MAE={champ['mae']:.4f}")
    print(f"  Stage 26 Raw Candidate      : R²={cand['r2']:.6f}, SSE={cand['sse']:.4f}, r={cand['r']:.4f}, MAE={cand['mae']:.4f}")
    print(f"  Delta (Stage 26 - Stage 25) : ΔR²={cand['delta_r2']:+.6f}, ΔSSE={cand['delta_sse']:+.4f}")
    print(f"\nFinal Verdict: {verdict}")

    os.makedirs("results/stage26", exist_ok=True)

    # 3. Write STAGE26_RESULT.txt
    res_text = f"""================================================================================
STAGE 26 - BENCHMARK EVALUATION RESULT
================================================================================
Frozen Benchmark (N=976, SST=1444.0118, Unseen Complexes=93):

Stage 25 Working Champion : R² = {champ['r2']:.6f}, SSE = {champ['sse']:.4f}, r = {champ['r']:.4f}, MAE = {champ['mae']:.4f}, RMSE = {champ['rmse']:.4f}
Stage 26 Raw Candidate    : R² = {cand['r2']:.6f}, SSE = {cand['sse']:.4f}, r = {cand['r']:.4f}, MAE = {cand['mae']:.4f}, RMSE = {cand['rmse']:.4f}
Delta (Raw - Champion)    : ΔR² = {cand['delta_r2']:+.6f}, ΔSSE = {cand['delta_sse']:+.4f}

Promotion Condition: R² > 0.257947 AND SSE < 1071.5330
Promotion Status   : {"PROMOTED" if result['is_promoted'] else "REJECTED (DELIVERY GATED)"}

VERDICT:
{verdict}
================================================================================
"""
    with open("results/stage26/STAGE26_RESULT.txt", "w") as f:
        f.write(res_text)

    # 4. Save STAGE26_PREDICTIONS.csv
    df_preds = pd.DataFrame({
        "mutation_key": df_bench['canonical_mutation_key'],
        "pdb_id": df_bench['pdb_id'],
        "y_true": y_true,
        "y_stage25_champ": y_stage25,
        "y_stage26_raw": y_cand_raw,
        "y_delivered": result['delivery']['predictions'],
        "r_mechanism": pred_data['r_hat_bench']
    })
    df_preds.to_csv("results/stage26/STAGE26_PREDICTIONS.csv", index=False)

    # 5. Build Ablation Matrix
    ablation_keys = [
        ("A", "Stage 25 Working Champion", "pred_A"),
        ("B", "Local WT->MUT graph difference", "pred_B"),
        ("C", "Mechanism decomposition", "pred_C"),
        ("D", "C + complex GRL", "pred_D"),
        ("E", "D + cross-complex contrastive", "pred_E"),
        ("F", "E + DRO", "pred_F"),
        ("G", "F + mechanism-aware pairwise loss", "pred_G"),
        ("H", "G + counterfactual deletion", "pred_H"),
        ("I", "H + counterfactual restoration", "pred_I"),
        ("J", "I + mechanism prototypes", "pred_J"),
        ("K", "J + global beta correction", "pred_K"),
        ("L", "Full Stage 26 candidate", "pred_L"),
        ("M", "Full model without adversarial invariance", "pred_M"),
        ("N", "Full model without contrastive learning", "pred_N"),
        ("O", "Full model without DRO", "pred_O"),
        ("P", "Full model without counterfactual features", "pred_P"),
        ("Q", "Random mechanism control", "pred_Q"),
        ("R", "Shuffled WT/MUT control", "pred_R"),
        ("S", "Shuffled mechanism labels", "pred_S"),
        ("T", "Shuffled residuals control", "pred_T"),
    ]

    ablation_rows = []
    for model_id, desc, pred_key in ablation_keys:
        p = pred_data[pred_key]
        sse_m = float(np.sum((y_true - p) ** 2))
        r2_m = float(1.0 - (sse_m / sst))
        r_m = float(np.corrcoef(y_true, p)[0, 1]) if np.std(p) > 1e-6 else 0.0
        mae_m = float(np.mean(np.abs(y_true - p)))
        rmse_m = float(np.sqrt(np.mean((y_true - p) ** 2)))
        ablation_rows.append({
            "model_id": model_id,
            "description": desc,
            "r2": r2_m,
            "sse": sse_m,
            "r": r_m,
            "mae": mae_m,
            "rmse": rmse_m
        })

    df_abl = pd.DataFrame(ablation_rows)
    md_abl = f"""# STAGE 26 — ABLATION MATRIX

Evaluated on Frozen Benchmark ($N=976$, $\\mathrm{{SST}}=1444.0118$, 93 unseen complexes).

| Model ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for _, row in df_abl.iterrows():
        md_abl += f"| **{row['model_id']}** | {row['description']} | {row['r2']:.6f} | {row['sse']:.4f} | {row['r']:.4f} | {row['mae']:.4f} | {row['rmse']:.4f} |\n"

    md_abl += f"""
### Key Findings & Verdict
- **Working Champion Baseline (Model A)**: $R^2 = 0.257947, \\mathrm{{SSE}} = 1071.5330$.
- **Full Stage 26 Candidate (Model L)**: $R^2 = {cand['r2']:.6f}, \\mathrm{{SSE}} = {cand['sse']:.4f}$.
- **Final Safety Gate Verdict**: `{verdict}`.
"""
    with open("results/stage26/STAGE26_ABLATION_MATRIX.md", "w") as f:
        f.write(md_abl)

    print("Exported STAGE26_RESULT.txt, STAGE26_PREDICTIONS.csv, and STAGE26_ABLATION_MATRIX.md")
    print("Step 28 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_benchmark()
