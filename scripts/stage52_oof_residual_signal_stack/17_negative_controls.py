"""
Stage 52 - Step 17: Negative Controls & Null Hypothesis Tests
Runs >=1000 replicates across 7 pre-registered null controls:
  Null A: Shuffle expert predictions between complexes
  Null B: Shuffle individual mutation predictions
  Null C: Shuffle expert identities (permute weights across expert columns)
  Null D: Random expert weights
  Null E: Random uncertainty gate
  Null F: Target permutation
  Null G: Complex-ID permutation
Reports mean, median, 2.5%, 50%, 97.5%, and empirical p-values.
Produces results/stage52/stage52_negative_controls.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR


N_REPLICATES = 1000


def run_negative_controls():
    print("=" * 80)
    print(f"STAGE 52 - STEP 17: NEGATIVE CONTROLS ({N_REPLICATES} REPLICATES EACH)")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]
    folds = data["folds"]
    complex_ids = data["complex_ids"]
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]

    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]
    C_active = C_oof[:, active_indices]
    n_feats = C_active.shape[1]
    N = len(y_true)

    base_sse = float(np.sum((y_true - y_s41)**2))

    # Compute genuine stack OOF predictions
    genuine_oof_preds = np.zeros_like(y_true)
    outer_weights = []
    for f in np.unique(folds):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        rg = Ridge(alpha=100.0, fit_intercept=False)
        rg.fit(C_active[tr_idx], e41[tr_idx])
        outer_weights.append(rg.coef_)
        genuine_oof_preds[val_idx] = y_s41[val_idx] + rg.predict(C_active[val_idx])

    genuine_sse = float(np.sum((y_true - genuine_oof_preds)**2))
    genuine_dsse = genuine_sse - base_sse
    c_genuine = genuine_oof_preds - y_s41
    mean_weights = np.mean(outer_weights, axis=0)

    print(f"  Genuine Stack OOF Delta SSE: {genuine_dsse:+.4f} (Base SSE: {base_sse:.2f})")

    rng = np.random.RandomState(42)
    unique_complexes = np.unique(complex_ids)

    null_definitions = ["Null_A_Complex_Shuffle", "Null_B_Mutation_Shuffle",
                        "Null_C_Identity_Shuffle", "Null_D_Random_Weights",
                        "Null_E_Random_Gate", "Null_F_Target_Permutation",
                        "Null_G_Complex_ID_Permutation"]

    records = []

    for null_name in null_definitions:
        deltas = np.zeros(N_REPLICATES)

        for rep in range(N_REPLICATES):
            if null_name == "Null_A_Complex_Shuffle":
                # Shuffle whole complex blocks
                perm_c = rng.permutation(unique_complexes)
                comp_map = dict(zip(unique_complexes, perm_c))
                shuffled_idx = np.zeros(N, dtype=int)
                for orig_cid, new_cid in comp_map.items():
                    orig_mask = np.where(complex_ids == orig_cid)[0]
                    new_mask = np.where(complex_ids == new_cid)[0]
                    shuffled_idx[orig_mask] = new_mask[np.arange(len(orig_mask)) % len(new_mask)]
                c_null = c_genuine[shuffled_idx]
                sse_null = np.sum((y_true - (y_s41 + c_null))**2)

            elif null_name == "Null_B_Mutation_Shuffle":
                # Shuffle mutation predictions independently
                c_null = rng.permutation(c_genuine)
                sse_null = np.sum((y_true - (y_s41 + c_null))**2)

            elif null_name == "Null_C_Identity_Shuffle":
                # Permute learned weights across expert columns
                perm_w = rng.permutation(mean_weights)
                c_null = C_active @ perm_w
                sse_null = np.sum((y_true - (y_s41 + c_null))**2)

            elif null_name == "Null_D_Random_Weights":
                # Random weights of same norm
                rand_w = rng.randn(n_feats)
                rand_w = rand_w / np.linalg.norm(rand_w) * np.linalg.norm(mean_weights)
                c_null = C_active @ rand_w
                sse_null = np.sum((y_true - (y_s41 + c_null))**2)

            elif null_name == "Null_E_Random_Gate":
                # Random uncertainty gate
                rand_g = rng.uniform(0.0, 1.0, size=N)
                c_null = rand_g * c_genuine
                sse_null = np.sum((y_true - (y_s41 + c_null))**2)

            elif null_name == "Null_F_Target_Permutation":
                # Permute targets y_true
                y_perm = rng.permutation(y_true)
                sse_null = np.sum((y_perm - genuine_oof_preds)**2) - np.sum((y_perm - y_s41)**2) + base_sse

            elif null_name == "Null_G_Complex_ID_Permutation":
                # Permute complex IDs relative to features and labels
                perm_cids = rng.permutation(complex_ids)
                # Group by permuted cids to break genuine complex structure
                c_null = np.zeros(N)
                for cid in np.unique(perm_cids):
                    m = (perm_cids == cid)
                    c_null[m] = rng.permutation(c_genuine[m])
                sse_null = np.sum((y_true - (y_s41 + c_null))**2)

            deltas[rep] = sse_null - base_sse

        m_d = float(np.mean(deltas))
        med_d = float(np.median(deltas))
        p2_5 = float(np.percentile(deltas, 2.5))
        p50 = float(np.percentile(deltas, 50.0))
        p97_5 = float(np.percentile(deltas, 97.5))
        emp_p = float(np.mean(deltas <= genuine_dsse))
        frac_beat = emp_p

        passed = (emp_p < 0.05)

        records.append({
            "null_name": null_name,
            "mean_delta_sse": m_d,
            "median_delta_sse": med_d,
            "p2_5": p2_5,
            "p50": p50,
            "p97_5": p97_5,
            "empirical_p": emp_p,
            "frac_beating_genuine": frac_beat,
            "verdict": "PASSED" if passed else "FAILED"
        })

        print(f"  [{null_name:30s}] Mean dSSE: {m_d:+8.2f} | 95% CI: [{p2_5:+8.2f}, {p97_5:+8.2f}] | p-val: {emp_p:.4f} | {records[-1]['verdict']}")

    df_nulls = pd.DataFrame(records)
    out_csv = STAGE52_RESULTS_DIR / "stage52_negative_controls.csv"
    df_nulls.to_csv(out_csv, index=False)

    print(f"\n  [SAVED] {out_csv}")
    print("=" * 80)


if __name__ == "__main__":
    run_negative_controls()
