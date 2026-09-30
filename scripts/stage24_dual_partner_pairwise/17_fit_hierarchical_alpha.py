"""
Stage 24 - Step 17: Fit Hierarchical Partial Pooling Alpha
==========================================================
Per Section 14 & 15:
  Combines protein and DNA alpha estimates under an empirical Bayes hierarchical prior:
    alpha_P ~ N(alpha_global, tau^2)
    alpha_D ~ N(alpha_global, tau^2)
  with:
    alpha_global ~ N(0.10, broad_prior)
Compares:
  - no pooling
  - complete pooling
  - partial pooling
Saves to data/stage24/hierarchical_alpha_fit.json and results/stage24/stage24_alpha_analysis.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.hierarchical_pooling import HierarchicalPartialPooler

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 17: FIT HIERARCHICAL PARTIAL POOLING ALPHA")
    print("=" * 80)

    with open("data/stage24/protein_alpha_fit.json") as fp:
        res_p = json.load(fp)
    with open("data/stage24/dna_alpha_fit.json") as fp:
        res_d = json.load(fp)

    a_p = res_p['alpha_ols']
    var_p = max(res_p['var_fold_alpha'], 1e-6)

    a_d = res_d['alpha_ols']
    var_d = max(res_d['var_fold_alpha'], 1e-6)

    print(f"Empirical Inputs:")
    print(f"  Protein alpha_ols: {a_p:.6f} (var={var_p:.6e}, std={np.sqrt(var_p):.6f})")
    print(f"  DNA alpha_ols    : {a_d:.6f} (var={var_d:.6e}, std={np.sqrt(var_d):.6f})")

    pooler = HierarchicalPartialPooler(alpha_prior_mean=0.10, alpha_prior_var=0.04, tau2=0.005)

    # 1. No pooling
    a_p_nopool, a_d_nopool, a_g_nopool = pooler.pool(a_p, var_p, a_d, var_d, mode='no_pooling')
    # 2. Complete pooling
    a_p_comp, a_d_comp, a_g_comp = pooler.pool(a_p, var_p, a_d, var_d, mode='complete_pooling')
    # 3. Partial pooling
    a_p_part, a_d_part, a_g_part = pooler.pool(a_p, var_p, a_d, var_d, mode='partial_pooling')

    print(f"\nHierarchical Pooling Comparison:")
    print(f"  No Pooling       : alpha_P={a_p_nopool:.6f}, alpha_D={a_d_nopool:.6f}")
    print(f"  Complete Pooling : alpha_P={a_p_comp:.6f}, alpha_D={a_d_comp:.6f} (alpha_global={a_g_comp:.6f})")
    print(f"  Partial Pooling  : alpha_P={a_p_part:.6f}, alpha_D={a_d_part:.6f} (alpha_global={a_g_part:.6f})")

    records = [
        {"mode": "no_pooling", "alpha_protein": a_p_nopool, "alpha_dna": a_d_nopool, "alpha_global": a_g_nopool},
        {"mode": "complete_pooling", "alpha_protein": a_p_comp, "alpha_dna": a_d_comp, "alpha_global": a_g_comp},
        {"mode": "partial_pooling", "alpha_protein": a_p_part, "alpha_dna": a_d_part, "alpha_global": a_g_part},
        {"mode": "huber_robust", "alpha_protein": res_p['alpha_huber'], "alpha_dna": res_d['alpha_huber'], "alpha_global": 0.5 * (res_p['alpha_huber'] + res_d['alpha_huber'])},
        {"mode": "density_weighted", "alpha_protein": res_p['alpha_weighted'], "alpha_dna": res_d['alpha_weighted'], "alpha_global": 0.5 * (res_p['alpha_weighted'] + res_d['alpha_weighted'])}
    ]

    df_out = pd.DataFrame(records)
    df_out.to_csv("results/stage24/stage24_alpha_analysis.csv", index=False)

    out_json = {
        "protein": res_p,
        "dna": res_d,
        "pooling": {r['mode']: r for r in records}
    }

    with open("data/stage24/hierarchical_alpha_fit.json", "w") as fp:
        json.dump(out_json, fp, indent=2)

    print("Hierarchical alpha analysis saved to results/stage24/stage24_alpha_analysis.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
