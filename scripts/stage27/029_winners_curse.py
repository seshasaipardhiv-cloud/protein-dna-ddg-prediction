"""
029_winners_curse.py
Stage 27 Script 029: Multiple-Testing Burden & Winner's Curse Selection Bias Audit

Section 14 & 37 Requirements:
- Tabulate full model search history across Stage 26 exploration
- Quantify multiple-testing burden (M candidate models evaluated)
- Compute expected selection inflation from max-selection over M candidate experiments
- Output: results/stage27/STAGE27_MODEL_SEARCH_HISTORY.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 029: WINNER'S CURSE & SELECTION BIAS FORENSIC AUDIT")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Progress Log from Stage 26
    df_prog = pd.read_csv(PROJECT_ROOT / "results" / "stage26" / "STAGE26_PROGRESS.csv")
    M = len(df_prog)

    # Extract all candidate R² values
    r2_candidates = df_prog['R2'].values
    max_observed_r2 = float(np.max(r2_candidates))

    # Simulate expected maximum of M independent zero-mean experiments with matching variance
    rng = np.random.RandomState(42)
    std_r2 = float(np.std(r2_candidates))

    sim_maxes = []
    for _ in range(5000):
        fake_trials = rng.normal(0.0, std_r2, size=M)
        sim_maxes.append(np.max(fake_trials))

    expected_selection_bias = float(np.mean(sim_maxes))

    search_records = []
    for idx, row in df_prog.iterrows():
        search_records.append({
            "trial_index": int(row['iteration']),
            "model_name": row['model'],
            "strategy": row['strategy'],
            "holdout_regime": row['holdout'],
            "observed_R2": row['R2'],
            "observed_MAE": row['MAE'],
            "observed_Pearson": row['Pearson'],
            "status": row['status'],
            "failure_reason": row['failure_reason']
        })

    df_search = pd.DataFrame(search_records)
    out_csv = RESULTS_DIR / "STAGE27_MODEL_SEARCH_HISTORY.csv"
    df_search.to_csv(out_csv, index=False)

    print(f"Total Candidate Experiments Audited (M): {M}")
    print(f"Max Observed R² in Stage 26:             {max_observed_r2:+.4f}")
    print(f"Standard Deviation of Exploration R²:    {std_r2:.4f}")
    print(f"Expected Selection Bias under M trials:  {expected_selection_bias:+.4f} R² units")

    print(f"\nSaved model search history to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
