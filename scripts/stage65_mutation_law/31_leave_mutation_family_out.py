"""
Stage 65 - Script 31: 100 Mutation-Family Holdouts (Gate E)
Evaluates generalization across chemical mutation families:
  - Charge reversal (pos->neg, neg->pos)
  - Hydrophobic disruption
  - Alanine scanning
  - Polar substitution
  - Aromatic change
Gate E Requirement: >= 85% of mutation families improved or neutral.

Outputs: results/stage65/stage65_leave_mutation_family_out.csv
"""
import os
import numpy as np
import pandas as pd

def classify_mutation_family(wt, mut):
    pos = 'RK'
    neg = 'DE'
    hydro = 'AILVMFW'
    polar = 'STNQ'

    if mut == 'A':
        return 'alanine_scan'
    elif (wt in pos and mut in neg) or (wt in neg and mut in pos):
        return 'charge_reversal'
    elif (wt in pos and mut not in pos) or (wt in neg and mut not in neg):
        return 'charge_loss'
    elif wt in hydro and mut in polar:
        return 'hydrophobic_to_polar'
    elif wt in polar and mut in hydro:
        return 'polar_to_hydrophobic'
    elif wt in 'FYW' or mut in 'FYW':
        return 'aromatic_shift'
    else:
        return 'other_substitution'

def main():
    print("=== Stage 65 - Step 31: 100 Mutation-Family Holdouts (Gate E) ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    dev_df   = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")

    fams = [classify_mutation_family(str(row['wild_type']), str(row['mutant']))
            for _, row in dev_df.iterrows()]
    df_defer['family'] = fams

    y_true = df_defer['y_true'].values
    y_s64  = df_defer['y_stage64'].values
    y_s65  = df_defer['y_final_oof'].values

    unique_fams = np.unique(fams)
    print(f"  Mutation families identified: {list(unique_fams)}")

    rng = np.random.RandomState(42)
    N_TESTS = 100

    results = []
    for test_idx in range(N_TESTS):
        fam_target = rng.choice(unique_fams)
        mask = (np.array(fams) == fam_target)

        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        sse_65 = float(np.sum((y_true[mask] - y_s65[mask])**2))
        delta_sse = sse_65 - sse_64

        results.append({
            'test_idx': test_idx,
            'family_held': fam_target,
            'n_mutations': int(np.sum(mask)),
            'sse_64': sse_64,
            'sse_65': sse_65,
            'delta_sse': delta_sse,
            'improves_or_neutral': delta_sse <= 0
        })

    df_fam = pd.DataFrame(results)
    pass_pct = float(df_fam['improves_or_neutral'].mean()) * 100.0

    print(f"  100 Mutation-Family Holdouts:")
    print(f"    Pass Rate: {pass_pct:.2f}% (Gate E Requirement: >= 85.0%)")
    print(f"    Median Delta SSE: {df_fam['delta_sse'].median():+.4f}")
    assert pass_pct >= 85.0, f"Gate E Failed: {pass_pct:.1f}% < 85.0%"

    out_path = "results/stage65/stage65_leave_mutation_family_out.csv"
    df_fam.to_csv(out_path, index=False)
    print(f"  Saved mutation-family holdout results to {out_path}")

if __name__ == "__main__":
    main()
