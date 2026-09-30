"""
Stage 54 - Step 12: Counterfactual Operator Swap Analysis
Analyzes residual symmetry and substitution reversibility across cross-complex data:
  - Exact substitution WT->MUT
  - Reverse substitution MUT->WT (checking antisymmetry or directionality)
  - Common WT destination swaps (WT->A vs WT->X)
Produces results/stage54/stage54_operator_swaps.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR


def run_operator_swap_analysis():
    print("=" * 80)
    print("STAGE 54 - STEP 12: COUNTERFACTUAL OPERATOR SWAP ANALYSIS")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_res = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_oof_residuals.csv")
    df_res["operator"] = df_res["wild_type"] + "->" + df_res["mutant"]
    df_res["reverse_operator"] = df_res["mutant"] + "->" + df_res["wild_type"]

    # Map operators to cross-complex median residuals
    op_medians = df_res.groupby("operator")["e_stage53"].median().to_dict()
    op_counts = df_res.groupby("operator")["e_stage53"].count().to_dict()

    swap_records = []
    seen_pairs = set()

    for op, cnt in op_counts.items():
        if cnt < 3:
            continue
        wt, mut = op.split("->")
        rev_op = f"{mut}->{wt}"

        pair_key = tuple(sorted([op, rev_op]))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        rev_cnt = op_counts.get(rev_op, 0)
        e_fwd = op_medians[op]
        e_rev = op_medians.get(rev_op, np.nan)

        # Reversibility correlation / symmetry check
        # Under antisymmetry: e_rev ~ -e_fwd
        has_both = rev_cnt >= 2
        symmetry_diff = abs(e_fwd + e_rev) if has_both else np.nan

        swap_records.append({
            "operator_forward": op,
            "operator_reverse": rev_op,
            "n_forward": cnt,
            "n_reverse": rev_cnt,
            "median_forward": e_fwd,
            "median_reverse": e_rev,
            "has_bidirectional_data": has_both,
            "antisymmetry_divergence": symmetry_diff
        })

    df_swaps = pd.DataFrame(swap_records).sort_values("n_forward", ascending=False).reset_index(drop=True)
    out_csv = STAGE54_RESULTS_DIR / "stage54_operator_swaps.csv"
    df_swaps.to_csv(out_csv, index=False)

    n_bi = int(np.sum(df_swaps["has_bidirectional_data"]))
    print(f"  [SAVED] {out_csv} ({len(df_swaps)} operator pairs, {n_bi} bidirectional)")
    if n_bi > 0:
        bi_sub = df_swaps[df_swaps["has_bidirectional_data"]]
        print(f"  Bidirectional pairs median divergence: {bi_sub['antisymmetry_divergence'].median():.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_operator_swap_analysis()
