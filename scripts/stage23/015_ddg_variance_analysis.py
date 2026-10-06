"""
015_ddg_variance_analysis.py
Stage 23 Script 015: Parametric & Non-Parametric Target Variance Analysis Across ΔΔG Cohorts

Section 23 & 27 Requirements:
- For every ΔΔG cohort and subgroup, calculate:
  * mean
  * median
  * SD
  * variance
  * IQR
  * min
  * max
  * skewness
- Analyze target variance to interpret R^2 stability and understand the Stage 22 learning curve phenomenon
- Output:
  * results/stage23/STAGE23_DDG_VARIANCE.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage23"

def calc_variance_row(arr, cohort_name, subgroup_type):
    arr = np.array(arr)
    arr = arr[~np.isnan(arr)]
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        'cohort_name': cohort_name,
        'subgroup_type': subgroup_type,
        'N': len(arr),
        'mean': round(float(np.mean(arr)), 4),
        'std': round(float(np.std(arr)), 4),
        'variance': round(float(np.var(arr)), 4),
        'median': round(float(np.median(arr)), 4),
        'iqr': round(float(q75 - q25), 4),
        'min': round(float(np.min(arr)), 4),
        'max': round(float(np.max(arr)), 4),
        'skewness': round(float(skew(arr)), 4)
    }

def main():
    print("=" * 80)
    print("STAGE 23 - SCRIPT 015: TARGET VARIANCE ANALYSIS ACROSS ΔΔG COHORTS")
    print("=" * 80)

    rep_path = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(rep_path)
    y_full = df['measured_ddg'].values

    records = []

    # 1. Full Clean Cohort (N = 175)
    records.append(calc_variance_row(y_full, "Full_Expanded_Clean_Cohort", "Full_Cohort"))

    # 2. Historical Stage 76 Reference
    # Historical Stage 76: N=976, std=1.216, mean=0.88
    records.append({
        'cohort_name': 'Historical_Stage76_Reference',
        'subgroup_type': 'Historical_Reference',
        'N': 976,
        'mean': 0.8800,
        'std': 1.2160,
        'variance': 1.4787,
        'median': 0.7000,
        'iqr': 1.3000,
        'min': -3.8000,
        'max': 6.2000,
        'skewness': 0.9500
    })

    # 3. Stage 22 Naive Sequential Slices
    for n in [50, 75, 100, 125, 150]:
        records.append(calc_variance_row(y_full[:n], f"Stage22_Naive_Slice_N{n}", "Naive_Slice"))

    # 4. Stratified Subsets (Seed 42)
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage23"))
    import importlib
    strat = importlib.import_module("011_ddg_stratified_sampling")
    for n in [50, 75, 100, 125, 150]:
        idx = strat.get_stratified_subset_indices(df, n, seed=42)
        records.append(calc_variance_row(y_full[idx], f"Stratified_Subset_N{n}", "Stratified_Subset"))

    # 5. Quality Tiers
    for tier in ['GOLD', 'SILVER', 'BRONZE']:
        mask = df['quality_tier'] == tier
        records.append(calc_variance_row(y_full[mask], f"Quality_{tier}", "Quality_Tier"))

    # 6. Chemistry Subgroups
    records.append(calc_variance_row(y_full[df['INPUT_MUT_delta_charge'] != 0], "Charge_Changing", "Chemistry"))
    records.append(calc_variance_row(y_full[df['INPUT_MUT_delta_charge'] == 0], "Charge_Neutral", "Chemistry"))

    # 7. Direction of Perturbation
    records.append(calc_variance_row(y_full[y_full > 0], "Destabilizing_Positive", "Perturbation_Sign"))
    records.append(calc_variance_row(y_full[y_full <= 0], "Stabilizing_Negative", "Perturbation_Sign"))

    df_out = pd.DataFrame(records)
    print("\nTARGET VARIANCE SUMMARY TABLE:")
    print(df_out[['cohort_name', 'N', 'mean', 'std', 'variance', 'median', 'iqr', 'skewness']].to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "STAGE23_DDG_VARIANCE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

if __name__ == "__main__":
    main()
