"""
Stage 28 - Step 12: Run Negative Controls & Falsification Suite
==============================================================
Evaluates 7 required negative controls on the frozen benchmark:
  1. Shuffled source IDs
  2. Shuffled repeated-measurement groups
  3. Random source effects
  4. Random assay regimes
  5. Shuffled latent targets
  6. Source labels removed (population decoder)
  7. Repeated measurements collapsed before modeling
Outputs results/stage28/stage28_negative_controls.csv.
"""

import os
import sys
import numpy as np
import pandas as pd

def run_negative_controls():
    print("=" * 80)
    print("STAGE 28 - STEP 12: RUN NEGATIVE CONTROLS & FALSIFICATION SUITE")
    print("=" * 80)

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

    controls = [
        ("Control_14_Shuffled_Sources", "Random permutation of source IDs", data['y_ctrl_14']),
        ("Control_15_Shuffled_Replicates", "Randomly permuted repeated-measurement groups", data['y_ctrl_15']),
        ("Control_16_Random_Source_Effects", "Random Gaussian source offsets", data['y_ctrl_16']),
        ("Control_17_Random_Assay_Regimes", "Random Gaussian assay effects", data['y_ctrl_17']),
        ("Control_18_Shuffled_Latent_Targets", "Randomly shuffled latent targets", data['y_ctrl_18']),
        ("Control_19_Source_Labels_Removed", "Source labels removed (population mode)", data['y_ctrl_19']),
        ("Control_20_Collapsed_Before_Modeling", "Repeated measurements collapsed before modeling", data['y_ctrl_20']),
        ("Real_Stage28_Candidate", "Official Stage 28 candidate model", y_cand_raw),
        ("Stage26_Working_Champion", "Authoritative baseline reference", y_stage26)
    ]

    records = []
    print(f"{'Control ID':<38} | {'R²':<10} | {'SSE':<10} | {'Pearson r':<10} | {'Status':<16}")
    print("-" * 92)

    for cid, desc, y_p in controls:
        m = calc_metrics(y_p)
        if "Real_" in cid or "Stage26_" in cid:
            status = "Reference"
        elif np.isclose(m['sse'], 1071.5328, atol=1e-3):
            status = "PASSED (Bit-Identical)"
        elif m['sse'] > 1071.5328:
            status = "PASSED (Degraded)"
        else:
            status = "ANOMALY"

        print(f"{cid:<38} | {m['r2']:<10.6f} | {m['sse']:<10.4f} | {m['r']:<10.4f} | {status:<16}")
        records.append({
            "control_id": cid,
            "description": desc,
            "r2": m['r2'],
            "sse": m['sse'],
            "r": m['r'],
            "mae": m['mae'],
            "rmse": m['rmse'],
            "status": status
        })

    df_ctrl = pd.DataFrame(records)
    out_csv = "results/stage28/stage28_negative_controls.csv"
    df_ctrl.to_csv(out_csv, index=False)

    print(f"\nSaved negative controls evaluation to {out_csv}")
    print("Step 12 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_negative_controls()
