"""
Stage 54 - Step 04: Build Mutation Operator Atlas
Computes cross-complex empirical residual statistics for recurring mutation operators (WT->MUT):
  - Number of observations (N)
  - Number of independent complexes (N_complexes)
  - Residual mean, median, MAD
  - Directional sign fraction P(e > 0)
  - Robust standard error
Produces results/stage54/stage54_operator_atlas.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR
from src.models.stage54.operator import get_mutation_hierarchy


def run_mutation_operator_atlas():
    print("=" * 80)
    print("STAGE 54 - STEP 04: BUILD MUTATION OPERATOR ATLAS")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_res = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_oof_residuals.csv")

    # Group by exact mutation operator
    df_res["operator"] = df_res["wild_type"] + "->" + df_res["mutant"]

    atlas_records = []
    unique_operators = df_res["operator"].unique()

    for op in unique_operators:
        sub = df_res[df_res["operator"] == op]
        wt = sub["wild_type"].iloc[0]
        mut = sub["mutant"].iloc[0]
        hier = get_mutation_hierarchy(wt, mut)

        e_vals = sub["e_stage53"].values
        n_obs = len(sub)
        n_c = sub["complex_id"].nunique()

        mean_e = float(np.mean(e_vals))
        med_e = float(np.median(e_vals))
        mad_e = float(np.median(np.abs(e_vals - med_e)))
        p_pos = float(np.mean(e_vals > 0))
        rob_se = float((mad_e + 1e-4) / np.sqrt(n_obs))

        atlas_records.append({
            "operator": op,
            "wild_type": wt,
            "mutant": mut,
            "level2_physchem": hier["level2_physchem"],
            "level3_charge": hier["level3_charge"],
            "level4_hydro": hier["level4_hydro"],
            "level5_family": hier["level5_family"],
            "n_observations": n_obs,
            "n_complexes": n_c,
            "residual_mean": mean_e,
            "residual_median": med_e,
            "residual_mad": mad_e,
            "fraction_positive": p_pos,
            "robust_se": rob_se,
            "directional_bias": 2.0 * p_pos - 1.0
        })

    df_atlas = pd.DataFrame(atlas_records).sort_values("n_observations", ascending=False).reset_index(drop=True)
    out_csv = STAGE54_RESULTS_DIR / "stage54_operator_atlas.csv"
    df_atlas.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv} ({len(df_atlas)} distinct operators)")
    print(f"  Top 5 recurring operators:")
    for _, row in df_atlas.head(5).iterrows():
        print(f"    {row['operator']:<6} | N={row['n_observations']:3d} | Complexes={row['n_complexes']:2d} | Median e={row['residual_median']:+.4f} | P(e>0)={row['fraction_positive']:.3f}")
    print("=" * 80)


if __name__ == "__main__":
    run_mutation_operator_atlas()
