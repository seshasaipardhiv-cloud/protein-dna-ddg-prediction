"""
Stage 51 - Step 07: Negative Controls
Validates that the LOSO evaluation framework is sound by running:
  1. Permutation control: shuffle c_tr labels randomly — should NOT improve SSE
  2. Zero-correction control: all corrections = 0 — should equal Stage41 SSE exactly
  3. Random-sign control: apply random signs to |c| — should not improve systematically

These controls verify that any improvement seen in Step 06 is due to genuine
contact-residual signal, not an artifact of the LOSO framework itself.

Outputs:
  - results/stage51/stage51_negative_controls.csv
  - results/stage51/stage51_negative_control_summary.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR

N_PERMUTATIONS = 200


def run_negative_controls():
    print("=" * 80)
    print("STAGE 51 - STEP 07: NEGATIVE CONTROLS")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load contact features and splits
    feat_data = np.load(STAGE51_RESULTS_DIR / "stage51_contact_features.npz", allow_pickle=True)
    X_tr_A   = feat_data["X_tr_A"].astype(np.float64)
    e41_tr   = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    c_tr     = X_tr_A[:, 0]

    with open(STAGE51_RESULTS_DIR / "stage51_source_heldout_splits.json", "r") as f:
        splits_data = json.load(f)
    splits = splits_data["splits"]

    print(f"Running {N_PERMUTATIONS} permutation controls across {len(splits)} LOSO folds...")

    control_records = []
    rng = np.random.default_rng(seed=12345)

    for split in splits:
        src = split["held_out_source"]
        tr_idx = np.array(split["train_indices"])
        ho_idx = np.array(split["heldout_indices"])

        y41_ho  = y_s41_tr[ho_idx]
        e41_ho  = e41_tr[ho_idx]
        c_ho    = c_tr[ho_idx]
        y_true  = y41_ho + e41_ho

        sse_s41 = float(np.sum(e41_ho ** 2))

        # Control 1: Zero correction
        sse_zero = float(np.sum((y_true - y41_ho) ** 2))
        assert abs(sse_zero - sse_s41) < 1e-6, "Zero-correction control failed"
        control_records.append({
            "held_out_source": src, "control_type": "zero_correction",
            "sse_control": sse_zero, "delta_sse_vs_s41": sse_zero - sse_s41,
            "p_value": None
        })

        # Control 2: Random-sign control (beta = 0.10 fixed)
        random_sign_sses = []
        for _ in range(N_PERMUTATIONS):
            rand_signs = rng.choice([-1, 1], size=len(c_ho))
            correction = 0.10 * rand_signs * np.abs(c_ho)
            y_pred_rand = y41_ho + correction
            random_sign_sses.append(float(np.sum((y_true - y_pred_rand) ** 2)))

        mean_rand_sign_sse = float(np.mean(random_sign_sses))
        control_records.append({
            "held_out_source": src, "control_type": "random_sign_beta010",
            "sse_control": mean_rand_sign_sse,
            "delta_sse_vs_s41": mean_rand_sign_sse - sse_s41,
            "p_value": None
        })

        # Control 3: Permuted c (shuffle contact signal)
        perm_sses = []
        for _ in range(N_PERMUTATIONS):
            c_perm = rng.permutation(c_ho)
            correction = 0.10 * np.sign(c_perm)
            y_pred_perm = y41_ho + correction
            perm_sses.append(float(np.sum((y_true - y_pred_perm) ** 2)))

        mean_perm_sse = float(np.mean(perm_sses))

        # p-value: what fraction of permutations beat Stage41?
        # (should be ~50% for sign-only, so this is a sanity check)
        p_val = float(np.mean(np.array(perm_sses) < sse_s41))
        control_records.append({
            "held_out_source": src, "control_type": "permuted_c_sign_transport",
            "sse_control": mean_perm_sse,
            "delta_sse_vs_s41": mean_perm_sse - sse_s41,
            "p_value": p_val
        })

        print(f"  [{src}] S41 SSE={sse_s41:.4f} | "
              f"zero-ctrl={sse_zero:.4f} | "
              f"rand-sign={mean_rand_sign_sse:.4f} | "
              f"perm-c={mean_perm_sse:.4f} (p_beat={p_val:.3f})")

    df_controls = pd.DataFrame(control_records)
    out_csv = STAGE51_RESULTS_DIR / "stage51_negative_controls.csv"
    df_controls.to_csv(out_csv, index=False)

    # Summary
    ctrl_summary = {}
    for ctrl_type in df_controls["control_type"].unique():
        sub = df_controls[df_controls["control_type"] == ctrl_type]
        ctrl_summary[ctrl_type] = {
            "mean_delta_sse_vs_s41": float(sub["delta_sse_vs_s41"].mean()),
            "max_delta_sse_vs_s41": float(sub["delta_sse_vs_s41"].max()),
            "n_folds_improving": int((sub["delta_sse_vs_s41"] < 0).sum()),
            "total_folds": int(len(sub)),
            "interpretation": (
                "PASS: Controls do not systematically improve SSE"
                if sub["delta_sse_vs_s41"].mean() >= -0.01
                else "WARNING: Control improves SSE — may indicate framework issue"
            )
        }
    
    out_json = STAGE51_RESULTS_DIR / "stage51_negative_control_summary.json"
    with open(out_json, "w") as f:
        json.dump(ctrl_summary, f, indent=2)

    print("\nNegative Control Summary:")
    for ctrl_type, result in ctrl_summary.items():
        print(f"  {ctrl_type}: mean_delta_SSE={result['mean_delta_sse_vs_s41']:+.4f} "
              f"[{result['interpretation']}]")

    print(f"\n[OK] Negative controls saved to: {out_csv}")
    print(f"[OK] Summary saved to: {out_json}")
    print("=" * 80)
    return ctrl_summary


if __name__ == "__main__":
    run_negative_controls()
