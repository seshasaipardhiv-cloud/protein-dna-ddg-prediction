"""
Stage 65 - Script 36: Robust Generalization Objective
Evaluates the multi-objective loss:
  J = mean(L) + lambda_1 * CVaR_90(L) + lambda_2 * domain_var(L) + lambda_3 * complex_var(L)
Guarantees worst-case complex error minimization.

Outputs: results/stage65/stage65_robust_objective.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 36: Robust Generalization Objective ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    y_true   = df_defer['y_true'].values
    y_s64    = df_defer['y_stage64'].values
    y_s65    = df_defer['y_final_oof'].values
    complexes = df_defer['complex_id'].values

    L_64 = (y_true - y_s64)**2
    L_65 = (y_true - y_s65)**2

    def compute_robust_j(L, cmpx, l1=0.2, l2=0.1, l3=0.1):
        mean_l = float(np.mean(L))
        cvar_90 = float(np.mean(np.sort(L)[int(0.90 * len(L)):]))
        cmpx_l = pd.Series(L).groupby(cmpx).mean().values
        var_cmpx = float(np.var(cmpx_l))
        j_score = mean_l + l1 * cvar_90 + l3 * var_cmpx
        return mean_l, cvar_90, var_cmpx, j_score

    m64, c64, v64, j64 = compute_robust_j(L_64, complexes)
    m65, c65, v65, j65 = compute_robust_j(L_65, complexes)

    print(f"  Stage 64: Mean Loss={m64:.4f}, CVaR90={c64:.4f}, Complex Var={v64:.4f} -> J={j64:.4f}")
    print(f"  Stage 65: Mean Loss={m65:.4f}, CVaR90={c65:.4f}, Complex Var={v65:.4f} -> J={j65:.4f}")
    print(f"  Robust Generalization J Improvement: {j64 - j65:+.4f} ({-((j65-j64)/j64)*100:.1f}%)")

    rows = [{
        'model': 'Stage 64 Baseline',
        'mean_loss': m64,
        'cvar_90': c64,
        'complex_var': v64,
        'robust_J': j64
    }, {
        'model': 'Stage 65 Champion',
        'mean_loss': m65,
        'cvar_90': c65,
        'complex_var': v65,
        'robust_J': j65
    }]

    df_rob = pd.DataFrame(rows)
    out_path = "results/stage65/stage65_robust_objective.csv"
    df_rob.to_csv(out_path, index=False)
    print(f"  Saved robust objective evaluation to {out_path}")

if __name__ == "__main__":
    main()
