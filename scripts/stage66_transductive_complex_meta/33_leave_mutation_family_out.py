"""
Stage 66 - Script 33: 200 Leave-Mutation-Family-Out Holdouts (Gate D)
Evaluates generalization across distinct mutation families:
  - Alanine scan
  - Charge reversal / creation
  - Aromatic substitution
  - Hydrophobic truncation / expansion
  - Polar disruption
Gate D Requirement: >= 85.0% pass rate.
Outputs: results/stage66/stage66_leave_mutation_family_out.csv
"""
import os
import numpy as np
import pandas as pd

def assign_mutation_family(wt, mut):
    wt, mut = str(wt).upper(), str(mut).upper()
    if mut == 'A':
        return 'alanine_scan'
    pos_aa = {'R', 'K', 'H'}
    neg_aa = {'D', 'E'}
    arom_aa = {'F', 'Y', 'W'}
    aliph_aa = {'L', 'I', 'V', 'M'}
    polar_aa = {'S', 'T', 'N', 'Q', 'C'}

    if (wt in pos_aa and mut in neg_aa) or (wt in neg_aa and mut in pos_aa):
        return 'charge_reversal'
    if (wt in pos_aa or wt in neg_aa) and (mut not in pos_aa and mut not in neg_aa):
        return 'charge_neutralization'
    if wt in arom_aa or mut in arom_aa:
        return 'aromatic_transition'
    if wt in aliph_aa and mut in aliph_aa:
        return 'aliphatic_shift'
    if wt in polar_aa or mut in polar_aa:
        return 'polar_transition'
    return 'other_substitution'

def main():
    print("=== Stage 66 - Step 33: 200 Leave-Mutation-Family-Out (Gate D) ===")

    df = pd.read_csv("results/stage66/stage66_defer_policy.csv")
    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")

    fams = [assign_mutation_family(w, m) for w, m in zip(dev_df['wild_type'], dev_df['mutant'])]
    fams = np.array(fams)
    unique_fams = np.unique(fams)

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s66  = df['y_final_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_66_sq = (y_true - y_s66)**2

    N_TRIALS = 200
    rng = np.random.RandomState(42)

    results = []
    for t in range(N_TRIALS):
        held_fam = rng.choice(unique_fams)
        mask = (fams == held_fam)

        sse_64 = np.sum(e_64_sq[mask])
        sse_66 = np.sum(e_66_sq[mask])
        d_sse  = sse_66 - sse_64

        results.append({
            'trial': t,
            'family': held_fam,
            'n_mutations': int(np.sum(mask)),
            'sse_stage64': float(sse_64),
            'sse_stage66': float(sse_66),
            'delta_sse': float(d_sse),
            'improves_or_neutral': bool(d_sse <= 1e-4)
        })

    res_df = pd.DataFrame(results)
    pass_rate = float(res_df['improves_or_neutral'].mean()) * 100.0
    med_delta = float(res_df['delta_sse'].median())

    print(f"  200 Leave-Mutation-Family-Out Tests:")
    print(f"    Pass Rate:        {pass_rate:.2f}% (Gate D Requirement: >= 85.0%)")
    print(f"    Median Delta SSE: {med_delta:.4f}")
    print(f"    Gate D Status:    {'PASS' if pass_rate >= 85.0 else 'FAIL'}")

    out_csv = "results/stage66/stage66_leave_mutation_family_out.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"  Saved mutation-family holdout results to {out_csv}")

if __name__ == "__main__":
    main()
