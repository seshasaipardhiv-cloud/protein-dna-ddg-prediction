"""
Stage 52 - Step 16: Pseudo-Blind Validation on Development Complexes
Runs >=50 independent pseudo-blind splits:
  - Randomly selects 20-30 complete complexes from the development pool (N=258)
  - Completely hides them
  - Trains the candidate stack model on remaining complexes
  - Predicts the held-out complexes and computes Delta SSE and Delta R^2
Produces results/stage52/stage52_pseudoblind_results.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics


N_SPLITS = 50
HELDOUT_COMPLEX_COUNT = 25  # 25 complexes held out per split (approx 10% of dev pool)


def run_pseudoblind_validation():
    print("=" * 80)
    print("STAGE 52 - STEP 16: PSEUDO-BLIND DEVELOPMENT VALIDATION")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]
    complex_ids = data["complex_ids"]
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]

    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]
    C_active = C_oof[:, active_indices]

    unique_complexes = np.unique(complex_ids)
    n_total_complexes = len(unique_complexes)

    rng = np.random.RandomState(42)

    records = []

    for split_idx in range(1, N_SPLITS + 1):
        # Sample held-out complexes
        held_out_cids = rng.choice(unique_complexes, size=HELDOUT_COMPLEX_COUNT, replace=False)
        held_out_mask = np.isin(complex_ids, held_out_cids)
        train_mask = ~held_out_mask

        # Train stack model on pseudo-train complexes
        rg = Ridge(alpha=100.0, fit_intercept=False)
        rg.fit(C_active[train_mask], e41[train_mask])

        # Predict held-out pseudo-benchmark
        c_pred = rg.predict(C_active[held_out_mask])
        y_pred = y_s41[held_out_mask] + c_pred

        y_test = y_true[held_out_mask]
        y41_test = y_s41[held_out_mask]

        sse_41 = float(np.sum((y_test - y41_test)**2))
        sse_stack = float(np.sum((y_test - y_pred)**2))
        delta_sse = sse_stack - sse_41

        sst_test = float(np.sum((y_test - np.mean(y_test))**2))
        r2_41 = 1.0 - sse_41 / max(1e-12, sst_test)
        r2_stack = 1.0 - sse_stack / max(1e-12, sst_test)
        delta_r2 = r2_stack - r2_41

        # Check complex-level improvement
        improved = 0
        for cid in held_out_cids:
            c_m = (complex_ids[held_out_mask] == cid)
            if np.sum((y_test[c_m] - y_pred[c_m])**2) < np.sum((y_test[c_m] - y41_test[c_m])**2):
                improved += 1
        pct_imp = float(improved / len(held_out_cids) * 100.0)

        records.append({
            "split_id": split_idx,
            "n_heldout_complexes": len(held_out_cids),
            "n_heldout_mutations": int(np.sum(held_out_mask)),
            "sse_stage41": sse_41,
            "sse_stack": sse_stack,
            "delta_sse": delta_sse,
            "delta_r2": delta_r2,
            "pct_complex_improved": pct_imp,
            "stack_won": delta_sse < 0.0
        })

    df_pseudo = pd.DataFrame(records)
    out_csv = STAGE52_RESULTS_DIR / "stage52_pseudoblind_results.csv"
    df_pseudo.to_csv(out_csv, index=False)

    win_rate = float(np.mean(df_pseudo["stack_won"]) * 100.0)
    mean_dsse = float(np.mean(df_pseudo["delta_sse"]))
    median_dsse = float(np.median(df_pseudo["delta_sse"]))

    print(f"  [SAVED] {out_csv} ({len(df_pseudo)} splits)")
    print(f"  Pseudo-Blind Splits:       {N_SPLITS}")
    print(f"  Stack Win Rate (dSSE < 0): {win_rate:.1f}% ({df_pseudo['stack_won'].sum()}/{N_SPLITS})")
    print(f"  Mean Delta SSE:            {mean_dsse:+.2f}")
    print(f"  Median Delta SSE:          {median_dsse:+.2f}")
    print(f"  Mean Complex Improvement:  {df_pseudo['pct_complex_improved'].mean():.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    run_pseudoblind_validation()
