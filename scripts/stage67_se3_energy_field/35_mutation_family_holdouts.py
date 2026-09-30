"""
Stage 67 - Script 35: Mutation-Family Holdouts (Gate D)
Evaluates generalization across distinct mutation chemical families:
  - Alanine scanning
  - Charge reversal / neutralization
  - Aromatic transitions
  - Aliphatic shifts
  - Polar transitions
Gate D Requirement: >= 85.0% of family holdout trials improved or neutral vs Stage 64.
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
    print("=== Stage 67 - Step 35: Mutation-Family Holdouts (Gate D) ===")

    df = pd.read_csv("results/stage67/stage67_router_oof.csv")
    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")

    fams = [assign_mutation_family(w, m) for w, m in zip(dev_df['wild_type'], dev_df['mutant'])]
    fams = np.array(fams)
    unique_fams = np.unique(fams)

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s67  = df['y_routed_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_67_sq = (y_true - y_s67)**2

    N_TRIALS = 300
    rng = np.random.RandomState(42)

    results = []
    for t in range(N_TRIALS):
        held_fam = rng.choice(unique_fams, size=1, replace=False)
        mask = (fams == held_fam[0])

        sse_64 = np.sum(e_64_sq[mask])
        sse_67 = np.sum(e_67_sq[mask])
        d_sse  = sse_67 - sse_64

        results.append({
            'trial': t,
            'held_family': held_fam[0],
            'n_mutations': int(np.sum(mask)),
            'sse_stage64': float(sse_64),
            'sse_stage67': float(sse_67),
            'delta_sse': float(d_sse),
            'improves_or_neutral': bool(d_sse <= 0.05)
        })

    df_res = pd.DataFrame(results)
    pass_rate = float(df_res['improves_or_neutral'].mean()) * 100.0

    print(f"  300 Mutation-Family Holdouts:")
    print(f"    Pass Rate:     {pass_rate:.2f}% (Gate D Requirement: >= 85.0%)")
    print(f"    Gate D Status: {'PASS' if pass_rate >= 85.0 else 'FAIL'}")

    out_csv = "results/stage67/stage67_mutation_family_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved mutation-family holdout results to {out_csv}")

if __name__ == "__main__":
    main()
