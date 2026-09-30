"""
Stage 54 - Step 13: Residual Cycle Consistency Modeling
Tests thermodynamic and residual transitivity cycles across cross-complex mutation operators:
    Cycle: A -> B, B -> C, A -> C
    Cycle discrepancy: Delta_cycle = e(A->B) + e(B->C) - e(A->C)
Produces results/stage54/stage54_cycle_consistency.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR


def run_cycle_consistency():
    print("=" * 80)
    print("STAGE 54 - STEP 13: RESIDUAL CYCLE CONSISTENCY MODELING")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_res = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_oof_residuals.csv")
    df_res["operator"] = df_res["wild_type"] + "->" + df_res["mutant"]

    # Calculate median residual per operator
    op_stats = df_res.groupby("operator").agg(
        median_e=("e_stage53", "median"),
        n=("e_stage53", "count")
    ).reset_index()

    op_dict = {row["operator"]: (row["median_e"], row["n"]) for _, row in op_stats.iterrows()}
    aas = sorted(list(set(df_res["wild_type"]).union(set(df_res["mutant"]))))

    cycle_records = []

    for a in aas:
        for b in aas:
            if a == b: continue
            ab = f"{a}->{b}"
            if ab not in op_dict or op_dict[ab][1] < 2: continue

            for c in aas:
                if c == a or c == b: continue
                bc = f"{b}->{c}"
                ac = f"{a}->{c}"

                if bc in op_dict and ac in op_dict and op_dict[bc][1] >= 2 and op_dict[ac][1] >= 2:
                    e_ab = op_dict[ab][0]
                    e_bc = op_dict[bc][0]
                    e_ac = op_dict[ac][0]

                    cycle_diff = (e_ab + e_bc) - e_ac

                    cycle_records.append({
                        "cycle": f"{ab} + {bc} = {ac}",
                        "A": a, "B": b, "C": c,
                        "e_AB": e_ab,
                        "e_BC": e_bc,
                        "e_AC": e_ac,
                        "cycle_discrepancy": cycle_diff,
                        "abs_discrepancy": abs(cycle_diff),
                        "is_cycle_consistent": abs(cycle_diff) < 0.25
                    })

    df_cycles = pd.DataFrame(cycle_records).sort_values("abs_discrepancy").reset_index(drop=True)
    out_csv = STAGE54_RESULTS_DIR / "stage54_cycle_consistency.csv"
    df_cycles.to_csv(out_csv, index=False)

    n_cycles = len(df_cycles)
    n_cons = int(np.sum(df_cycles["is_cycle_consistent"])) if n_cycles > 0 else 0
    pct_cons = (n_cons / n_cycles * 100.0) if n_cycles > 0 else 0.0

    print(f"  [SAVED] {out_csv} ({n_cycles} cycles evaluated)")
    print(f"  Cycle consistent (|diff| < 0.25): {n_cons}/{n_cycles} ({pct_cons:.1f}%)")
    if n_cycles > 0:
        print(f"  Median cycle discrepancy: {df_cycles['abs_discrepancy'].median():.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_cycle_consistency()
