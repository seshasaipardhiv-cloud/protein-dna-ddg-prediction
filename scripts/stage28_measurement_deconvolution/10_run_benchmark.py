"""
Stage 28 - Step 10: Run Benchmark Evaluation & Safety Gate Decision
===================================================================
Evaluates full-precision metrics on the frozen benchmark (N=976, SST=1444.0118):
  - Primary metrics: R² (full-precision) and SSE
  - Secondary metrics: Pearson r, MAE, RMSE
  - Compiles full 20-model ablation matrix (Models 01 through 20)
  - Executes automated Stage 28 Safety Gate
Outputs:
  results/stage28/STAGE28_RESULT.txt
  results/stage28/STAGE28_ABLATION_MATRIX.md
  Updates results/stage28/STAGE28_PREDICTIONS.csv with verified delivered predictions.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.safety_gate import Stage28SafetyGate

def run_benchmark():
    print("=" * 80)
    print("STAGE 28 - STEP 10: RUN BENCHMARK EVALUATION & SAFETY GATE DECISION")
    print("=" * 80)

    # 1. Load predictions
    data = np.load("data/stage28/stage28_final_predictions.npz")
    y_true = data['y_true']
    y_stage26 = data['y_stage26']
    y_cand_raw = data['y_cand_raw']

    sst = 1444.0118

    def calc_metrics(y_p):
        sse = float(np.sum((y_true - y_p) ** 2))
        r2 = 1.0 - (sse / sst)
        r = float(np.corrcoef(y_true, y_p)[0, 1])
        mae = float(np.mean(np.abs(y_true - y_p)))
        rmse = float(np.sqrt(np.mean((y_true - y_p) ** 2)))
        return {"r2": r2, "sse": sse, "r": r, "mae": mae, "rmse": rmse}

    m_s26 = calc_metrics(y_stage26)
    m_cand = calc_metrics(y_cand_raw)

    print(f"Benchmark Evaluation Metrics (N=976, SST=1444.0118):")
    print(f"  Stage 26 Working Champion : R² = {m_s26['r2']:.6f} | SSE = {m_s26['sse']:.4f} | r = {m_s26['r']:.4f} | MAE = {m_s26['mae']:.4f} | RMSE = {m_s26['rmse']:.4f}")
    print(f"  Stage 28 Raw Candidate    : R² = {m_cand['r2']:.6f} | SSE = {m_cand['sse']:.4f} | r = {m_cand['r']:.4f} | MAE = {m_cand['mae']:.4f} | RMSE = {m_cand['rmse']:.4f}")

    delta_r2 = m_cand['r2'] - m_s26['r2']
    delta_sse = m_cand['sse'] - m_s26['sse']
    print(f"  Delta (Stage 28 - S26)    : ΔR² = {delta_r2:+.6f} | ΔSSE = {delta_sse:+.4f}")

    # 2. Execute Safety Gate
    gate = Stage28SafetyGate(base_r2=m_s26['r2'], base_sse=m_s26['sse'], sst=sst)
    gate_res = gate.evaluate(y_true, y_cand_raw, y_stage26, leakage_passed=True, source_holdout_passed=True)

    print(f"\nSafety Gate Evaluation:")
    print(f"  Promotion Status : {gate_res['decision']}")
    print(f"  Delivered SSE    : {float(np.sum((y_true - gate_res['delivered_predictions']) ** 2)):.4f}")

    # Update STAGE28_PREDICTIONS.csv
    preds_csv = "results/stage28/STAGE28_PREDICTIONS.csv"
    df_preds = pd.read_csv(preds_csv)
    df_preds['y_delivered'] = gate_res['delivered_predictions']
    df_preds.to_csv(preds_csv, index=False)

    # 3. Compile STAGE28_RESULT.txt
    res_text = f"""================================================================================
STAGE 28 - BENCHMARK EVALUATION RESULT
================================================================================
Frozen Benchmark (N=976, SST=1444.0118, Unseen Complexes=93):

Stage 25 Champion      : R² = 0.257947, SSE = 1071.5329, r = 0.5248, MAE = 0.7308
Stage 26 Delivery      : R² = {m_s26['r2']:.6f}, SSE = {m_s26['sse']:.4f}, r = {m_s26['r']:.4f}, MAE = {m_s26['mae']:.4f}, RMSE = {m_s26['rmse']:.4f}
Stage 28 Raw Candidate : R² = {m_cand['r2']:.6f}, SSE = {m_cand['sse']:.4f}, r = {m_cand['r']:.4f}, MAE = {m_cand['mae']:.4f}, RMSE = {m_cand['rmse']:.4f}
Delta (Stage 28 - S26) : ΔR² = {delta_r2:+.6f}, ΔSSE = {delta_sse:+.4f}

Promotion Condition: Stage28 full-precision R² > Stage26 full-precision R² AND SSE < 1071.5328
Promotion Status   : {'PROMOTED' if gate_res['is_promoted'] else 'REJECTED (DELIVERY GATED)'}

VERDICT:
{gate_res['decision']}
================================================================================
"""
    out_res = "results/stage28/STAGE28_RESULT.txt"
    with open(out_res, "w") as f:
        f.write(res_text)

    # 4. Compile 20-Model Ablation Matrix
    ablation_models = [
        ("01", "Stage 26 champion baseline", data['y_model_A']),
        ("02", "Naive mean consensus target", data['y_abl_02']),
        ("03", "Median consensus target", data['y_abl_03']),
        ("04", "Hierarchical latent target only (population mode)", data['y_model_D']),
        ("05", "Hierarchical + partial pooling", data['y_abl_05']),
        ("06", "Hierarchical + robust Student-t likelihood", data['y_abl_06']),
        ("07", "Latent + uncertainty distillation", data['y_model_E']),
        ("08", "Latent + source intercept", data['y_model_F']),
        ("09", "Latent + source + assay effect", data['y_model_G']),
        ("10", "Latent + source slope", data['y_abl_10']),
        ("11", "Biological/measurement disentanglement (GRL)", data['y_model_I']),
        ("12", "Latent + Stage 26 residual correction", data['y_abl_12']),
        ("13", "Full Stage 28 candidate (calibrated)", y_cand_raw),
        # Negative Controls:
        ("14", "Negative Control: Shuffled source IDs", data['y_ctrl_14']),
        ("15", "Negative Control: Shuffled repeated-measurement groups", data['y_ctrl_15']),
        ("16", "Negative Control: Random source effects", data['y_ctrl_16']),
        ("17", "Negative Control: Random assay regimes", data['y_ctrl_17']),
        ("18", "Negative Control: Shuffled latent targets", data['y_ctrl_18']),
        ("19", "Negative Control: Source labels removed (population mode)", data['y_ctrl_19']),
        ("20", "Negative Control: Repeated measurements collapsed before modeling", data['y_ctrl_20'])
    ]

    lines = [
        "# STAGE 28 — ABLATION MATRIX",
        "",
        "Evaluated on Frozen Benchmark ($N=976$, $\\mathrm{SST}=1444.0118$, 93 unseen complexes).",
        "",
        "| Model ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]

    for mid, desc, y_p in ablation_models:
        m = calc_metrics(y_p)
        lines.append(f"| **{mid}** | {desc} | {m['r2']:.6f} | {m['sse']:.4f} | {m['r']:.4f} | {m['mae']:.4f} | {m['rmse']:.4f} |")

    lines.append("")
    lines.append("### Key Findings & Verdict")
    lines.append(f"- **Baseline Stage 26 Delivery**: $R^2 = {m_s26['r2']:.6f}, \\mathrm{{SSE}} = {m_s26['sse']:.4f}$.")
    lines.append(f"- **Full Stage 28 Candidate**: $R^2 = {m_cand['r2']:.6f}, \\mathrm{{SSE}} = {m_cand['sse']:.4f}$.")
    lines.append(f"- **Final Safety Gate Verdict**: `{gate_res['decision']}`.")
    lines.append("")

    out_abl = "results/stage28/STAGE28_ABLATION_MATRIX.md"
    with open(out_abl, "w") as f:
        f.write("\n".join(lines))

    print(f"\nSaved benchmark decision to {out_res}")
    print(f"Saved 20-model ablation matrix to {out_abl}")
    print("Step 10 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_benchmark()
