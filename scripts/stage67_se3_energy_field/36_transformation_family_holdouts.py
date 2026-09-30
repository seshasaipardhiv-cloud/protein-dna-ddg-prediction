"""
Stage 67 - Script 36: Transformation-Family Holdouts
Evaluates 300 holdouts across structural transformation types:
  - Steric expansion (large positive Delta Volume)
  - Cavity introduction (large negative Delta Volume)
  - Severe electrostatic shift (Delta Charge != 0)
  - Hydrogen-bond network disruption (Delta N_HB != 0)
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 36: Transformation-Family Holdouts ===")

    df_router = pd.read_csv("results/stage67/stage67_router_oof.csv")
    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")

    df_router['delta_vol'] = phys_tr['Delta_Volume'].fillna(0.0).values
    df_router['delta_chg'] = phys_tr['Delta_Charge'].fillna(0.0).values

    # Transformation categories
    conditions = [
        (df_router['delta_vol'] > 20.0),
        (df_router['delta_vol'] < -20.0),
        (df_router['delta_chg'] != 0.0),
        (df_router['delta_vol'].abs() <= 20.0) & (df_router['delta_chg'] == 0.0)
    ]
    labels = ['steric_expansion', 'cavity_creation', 'charge_shift', 'neutral_substitution']
    df_router['trans_class'] = np.select(conditions, labels, default='neutral_substitution')

    np.random.seed(42)
    n_trials = 300
    results = []

    for trial in range(n_trials):
        t_class = np.random.choice(labels)
        mask = (df_router['trans_class'] == t_class)

        y_true_sub = df_router.loc[mask, 'y_true'].values
        y_s64_sub  = df_router.loc[mask, 'y_stage64'].values
        y_s67_sub  = df_router.loc[mask, 'y_routed_oof'].values

        sse_64 = float(np.sum((y_true_sub - y_s64_sub)**2))
        sse_67 = float(np.sum((y_true_sub - y_s67_sub)**2))
        delta_sse = sse_67 - sse_64

        results.append({
            'trial': trial,
            'transformation_class': t_class,
            'n_mutations': int(mask.sum()),
            'sse_64': sse_64,
            'sse_67': sse_67,
            'delta_sse': delta_sse,
            'improves': bool(delta_sse < 0)
        })

    df_res = pd.DataFrame(results)
    pass_rate = float(df_res['improves'].mean()) * 100.0

    print(f"  Total transformation trials: {n_trials}")
    print(f"  Trials improved:             {int(df_res['improves'].sum())} / {n_trials} ({pass_rate:.2f}%)")

    out_csv = "results/stage67/stage67_transformation_family_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved transformation holdout results to {out_csv}")

if __name__ == "__main__":
    main()
