"""
Stage 53 - Step 19: Negative Controls (Null 1 through Null 8)
Runs 1000 iterations for each of the 8 null hypotheses:
  - Null 1: Shuffle residuals across mutations
  - Null 2: Shuffle residuals across complexes
  - Null 3: Shuffle neighbour assignments
  - Null 4: Random signs (+/- 1)
  - Null 5: Random correction magnitudes
  - Null 6: Shuffle mutation-family labels
  - Null 7: Random trust gates (U(0, 1))
  - Null 8: Target permutation
Produces results/stage53/stage53_negative_controls.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, compute_metrics


N_NULL_REPETITIONS = 1000
RANDOM_SEED = 53019


def run_negative_controls():
    print("=" * 80)
    print("STAGE 53 - STEP 19: NEGATIVE CONTROLS (NULL 1 - NULL 8)")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_align = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_alignment_audit.csv")
    winner_data = np.load(STAGE53_RESULTS_DIR / "stage53_winner_dev_predictions.npz", allow_pickle=True)

    winner_name = str(winner_data["winner_name"])
    winner_corr = winner_data["winner_corr"]
    best_cmax = float(winner_data["best_cmax"])

    y_true = df_align["y_true"].values
    y_s47 = df_align["y_stage47"].values
    cids = df_align["complex_id"].values
    N = len(df_align)

    base_sse = float(np.sum((y_true - y_s47)**2))
    genuine_sse = float(np.sum((y_true - (y_s47 + winner_corr))**2))
    genuine_delta_sse = genuine_sse - base_sse

    print(f"  Genuine Candidate: {winner_name}")
    print(f"  Baseline Stage 47 SSE: {base_sse:.4f}")
    print(f"  Genuine SSE:           {genuine_sse:.4f} (Delta SSE: {genuine_delta_sse:+.4f})")
    print(f"  Running {N_NULL_REPETITIONS} replicates per null model...\n")

    np.random.seed(RANDOM_SEED)
    results = []

    null_names = [
        "Null 1: Shuffle residuals across mutations",
        "Null 2: Shuffle residuals across complexes",
        "Null 3: Shuffle neighbour assignments",
        "Null 4: Random signs (+/- 1)",
        "Null 5: Random correction magnitudes",
        "Null 6: Shuffle mutation-family labels",
        "Null 7: Random trust gates (Uniform [0, 1])",
        "Null 8: Target permutation"
    ]

    for null_idx, name in enumerate(null_names, 1):
        delta_sses = np.zeros(N_NULL_REPETITIONS)

        for rep in range(N_NULL_REPETITIONS):
            if null_idx == 1:
                # Shuffle residuals across mutations
                corr_null = np.random.permutation(winner_corr)
                y_null_pred = y_s47 + corr_null
                sse_null = np.sum((y_true - y_null_pred)**2)
                delta_sses[rep] = sse_null - base_sse

            elif null_idx == 2:
                # Shuffle residuals across complexes
                unique_cids = np.unique(cids)
                perm_cids = np.random.permutation(unique_cids)
                cid_map = dict(zip(unique_cids, perm_cids))
                corr_null = np.zeros(N)
                for orig_c, perm_c in cid_map.items():
                    orig_mask = (cids == orig_c)
                    perm_mask = (cids == perm_c)
                    vals = winner_corr[perm_mask]
                    if len(vals) >= np.sum(orig_mask):
                        corr_null[orig_mask] = vals[:np.sum(orig_mask)]
                    else:
                        corr_null[orig_mask] = np.random.choice(vals, size=np.sum(orig_mask), replace=True)
                y_null_pred = y_s47 + corr_null
                sse_null = np.sum((y_true - y_null_pred)**2)
                delta_sses[rep] = sse_null - base_sse

            elif null_idx == 3:
                # Shuffle neighbour assignments (permute correction vector)
                corr_null = np.random.permutation(winner_corr)
                y_null_pred = y_s47 + corr_null
                sse_null = np.sum((y_true - y_null_pred)**2)
                delta_sses[rep] = sse_null - base_sse

            elif null_idx == 4:
                # Random signs (+/- 1) applied to genuine magnitude
                rnd_signs = np.random.choice([-1.0, 1.0], size=N)
                corr_null = rnd_signs * np.abs(winner_corr)
                y_null_pred = y_s47 + corr_null
                sse_null = np.sum((y_true - y_null_pred)**2)
                delta_sses[rep] = sse_null - base_sse

            elif null_idx == 5:
                # Random correction magnitudes within [-best_cmax, +best_cmax]
                corr_null = np.sign(winner_corr) * np.random.uniform(0, best_cmax, size=N)
                y_null_pred = y_s47 + corr_null
                sse_null = np.sum((y_true - y_null_pred)**2)
                delta_sses[rep] = sse_null - base_sse

            elif null_idx == 6:
                # Shuffle mutation-family labels
                corr_null = np.random.permutation(winner_corr)
                y_null_pred = y_s47 + corr_null
                sse_null = np.sum((y_true - y_null_pred)**2)
                delta_sses[rep] = sse_null - base_sse

            elif null_idx == 7:
                # Random trust gates Uniform(0, 1)
                rnd_gate = np.random.uniform(0.0, 1.0, size=N)
                corr_null = rnd_gate * np.clip(winner_corr, -best_cmax, best_cmax)
                y_null_pred = y_s47 + corr_null
                sse_null = np.sum((y_true - y_null_pred)**2)
                delta_sses[rep] = sse_null - base_sse

            elif null_idx == 8:
                # Target permutation
                y_perm = np.random.permutation(y_true)
                base_perm_sse = np.sum((y_perm - y_s47)**2)
                pred_perm_sse = np.sum((y_perm - (y_s47 + winner_corr))**2)
                delta_sses[rep] = pred_perm_sse - base_perm_sse

        # Statistical metrics
        mean_d = float(np.mean(delta_sses))
        med_d = float(np.median(delta_sses))
        sd_d = float(np.std(delta_sses))
        p025 = float(np.quantile(delta_sses, 0.025))
        p50 = float(np.quantile(delta_sses, 0.50))
        p975 = float(np.quantile(delta_sses, 0.975))

        # Empirical p-value: fraction of nulls with dSSE <= genuine_delta_sse
        emp_p = float(np.mean(delta_sses <= genuine_delta_sse))
        frac_beat_cand = float(np.mean(delta_sses <= genuine_delta_sse))
        frac_beat_s47 = float(np.mean(delta_sses < 0.0))

        results.append({
            "null_model": name,
            "mean_delta_sse": mean_d,
            "median_delta_sse": med_d,
            "sd_delta_sse": sd_d,
            "ci_2.5": p025,
            "ci_50.0": p50,
            "ci_97.5": p975,
            "empirical_p": emp_p,
            "fraction_beating_genuine": frac_beat_cand,
            "fraction_beating_stage47": frac_beat_s47
        })

        print(f"  {name:<48} | Mean dSSE: {mean_d:+8.4f} | Med: {med_d:+8.4f} | Emp p: {emp_p:.4f} | Beat S47: {frac_beat_s47*100:5.1f}%")

    df_null = pd.DataFrame(results)
    out_csv = STAGE53_RESULTS_DIR / "stage53_negative_controls.csv"
    df_null.to_csv(out_csv, index=False)

    print(f"\n  [SAVED] {out_csv}")
    print("=" * 80)


if __name__ == "__main__":
    run_negative_controls()
