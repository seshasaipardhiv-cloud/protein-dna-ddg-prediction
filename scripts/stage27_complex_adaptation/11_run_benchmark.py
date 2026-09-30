"""
Stage 27 - Step 11: Official Benchmark Evaluation & Safety Gate
===============================================================
Evaluates Stage 27 raw candidate predictions and all 19 ablations on the frozen benchmark:
  N = 976, SST = 1444.0118, 93 unseen complexes.
Applies Stage27SafetyGate:
  Promotion strictly requires Stage27 full-precision R² > Stage26 full-precision R²
  AND Stage27 SSE < Stage26 SSE.
Outputs:
  - results/stage27/STAGE27_RESULT.txt
  - results/stage27/STAGE27_PREDICTIONS.csv
  - results/stage27/STAGE27_ABLATION_MATRIX.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.safety_gate import Stage27SafetyGate

def run_benchmark():
    print("=" * 80)
    print("STAGE 27 - STEP 11: OFFICIAL BENCHMARK EVALUATION & SAFETY GATE")
    print("=" * 80)

    # 1. Load predictions
    pred_data = np.load("data/stage27/stage27_final_predictions.npz")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = pred_data['y_true']
    y_stage25 = pred_data['y_stage25']
    y_stage26 = pred_data['y_stage26']
    y_cand_raw = pred_data['y_cand_raw']
    sst = 1444.0118

    # 2. Safety Gate evaluation against Stage 26 delivery
    gate = Stage27SafetyGate(champ_r2=0.257947, champ_sse=1071.5328, sst=sst)
    result = gate.evaluate(y_true, y_cand_raw, y_stage26)

    cand = result['candidate_raw']
    champ = result['working_champion']
    verdict = result['verdict']

    print(f"Benchmark Results (N={len(y_true)}, SST={sst:.4f}):")
    print(f"  Stage 25 Champion : R²={float(1.0 - np.sum((y_true-y_stage25)**2)/sst):.6f}, SSE={float(np.sum((y_true-y_stage25)**2)):.4f}")
    print(f"  Stage 26 Delivery : R²={champ['r2']:.6f}, SSE={champ['sse']:.4f}, r={champ['r']:.4f}, MAE={champ['mae']:.4f}")
    print(f"  Stage 27 Raw Cand : R²={cand['r2']:.6f}, SSE={cand['sse']:.4f}, r={cand['r']:.4f}, MAE={cand['mae']:.4f}")
    print(f"  Delta (S27 - S26) : ΔR²={cand['delta_r2']:+.6f}, ΔSSE={cand['delta_sse']:+.4f}")
    print(f"\nFinal Verdict: {verdict}")

    os.makedirs("results/stage27", exist_ok=True)

    # 3. Write STAGE27_RESULT.txt
    res_text = f"""================================================================================
STAGE 27 - BENCHMARK EVALUATION RESULT
================================================================================
Frozen Benchmark (N=976, SST=1444.0118, Unseen Complexes=93):

Stage 25 Champion      : R² = 0.257947, SSE = 1071.5329, r = 0.5248, MAE = 0.7308
Stage 26 Delivery      : R² = {champ['r2']:.6f}, SSE = {champ['sse']:.4f}, r = {champ['r']:.4f}, MAE = {champ['mae']:.4f}, RMSE = {champ['rmse']:.4f}
Stage 27 Raw Candidate : R² = {cand['r2']:.6f}, SSE = {cand['sse']:.4f}, r = {cand['r']:.4f}, MAE = {cand['mae']:.4f}, RMSE = {cand['rmse']:.4f}
Delta (Stage 27 - S26) : ΔR² = {cand['delta_r2']:+.6f}, ΔSSE = {cand['delta_sse']:+.4f}

Promotion Condition: Stage27 full-precision R² > Stage26 full-precision R² AND SSE < 1071.5328
Promotion Status   : {"PROMOTED" if result['is_promoted'] else "REJECTED (DELIVERY GATED)"}

VERDICT:
{verdict}
================================================================================
"""
    with open("results/stage27/STAGE27_RESULT.txt", "w") as f:
        f.write(res_text)

    # 4. Save STAGE27_PREDICTIONS.csv
    df_preds = pd.DataFrame({
        "mutation_key": df_bench['canonical_mutation_key'],
        "pdb_id": df_bench['pdb_id'],
        "y_true": y_true,
        "y_stage25_champ": y_stage25,
        "y_stage26_champ": y_stage26,
        "y_stage27_raw": y_cand_raw,
        "y_delivered": result['delivery']['predictions'],
        "r_moe_mixture": pred_data['r_hat'],
        "s_ood_shrinkage": pred_data['mutation_sood']
    })
    df_preds.to_csv("results/stage27/STAGE27_PREDICTIONS.csv", index=False)

    # 5. Build Ablation Matrix
    ablation_keys = [
        ("A", "Stage 25 champion", "pred_A"),
        ("B", "Stage 25 + simple complex set statistics", "pred_B"),
        ("C", "Stage 25 + DeepSets context", "pred_C"),
        ("D", "Stage 25 + latent regime router", "pred_D"),
        ("E", "D + mixture experts", "pred_E"),
        ("F", "E + residual orthogonalization", "pred_F"),
        ("G", "F + DRO", "pred_G"),
        ("H", "G + OT regime transport", "pred_H"),
        ("I", "H + OOD shrinkage", "pred_I"),
        ("J", "Full Stage 27 candidate", "pred_J"),
        ("K", "Full without set context (single-mutation mode)", "pred_K"),
        ("L", "Full without regime routing (uniform mixture)", "pred_L"),
        ("M", "Full without expert diversity loss", "pred_M"),
        ("N", "Full without OT transport", "pred_N"),
        ("O", "Full without OOD gate", "pred_O"),
        ("P", "Random regime assignments", "pred_P"),
        ("Q", "Shuffled complex identities", "pred_Q"),
        ("R", "Shuffled complex feature sets", "pred_R"),
        ("S", "Benchmark-label-independent random context", "pred_S")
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
    md_abl = f"""# STAGE 27 — ABLATION MATRIX

Evaluated on Frozen Benchmark ($N=976$, $\\mathrm{{SST}}=1444.0118$, 93 unseen complexes).

| Model ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for _, row in df_abl.iterrows():
        md_abl += f"| **{row['model_id']}** | {row['description']} | {row['r2']:.6f} | {row['sse']:.4f} | {row['r']:.4f} | {row['mae']:.4f} | {row['rmse']:.4f} |\n"

    md_abl += f"""
### Key Findings & Verdict
- **Baseline Stage 26 Delivery**: $R^2 = {champ['r2']:.6f}, \\mathrm{{SSE}} = {champ['sse']:.4f}$.
- **Full Stage 27 Candidate**: $R^2 = {cand['r2']:.6f}, \\mathrm{{SSE}} = {cand['sse']:.4f}$.
- **Final Safety Gate Verdict**: `{verdict}`.
"""
    with open("results/stage27/STAGE27_ABLATION_MATRIX.md", "w") as f:
        f.write(md_abl)

    print("Exported STAGE27_RESULT.txt, STAGE27_PREDICTIONS.csv, and STAGE27_ABLATION_MATRIX.md")
    print("Step 11 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_benchmark()
