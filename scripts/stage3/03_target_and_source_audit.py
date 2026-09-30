"""
Stage 3 - Step 3: Target / ddG Forensic Audit & Source Calibration
Analyzes target distributions across:
1. NABE
2. PNBACE / SAMPDI-derived
3. DeepPNI
4. Pooled Expanded Set (1,180)
5. Frozen Benchmark (976)

Produces:
- results/stage3/target_source_audit.csv
- results/stage3/source_calibration_audit.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

def compute_dist_stats(series, name, note=""):
    s = series.dropna().values
    n = len(s)
    if n == 0:
        return {}
    mean = np.mean(s)
    med = np.median(s)
    sd = np.std(s, ddof=1) if n > 1 else 0.0
    mad = float(stats.median_abs_deviation(s))
    min_val = np.min(s)
    max_val = np.max(s)
    frac_pos = np.mean(s > 0)
    frac_neg = np.mean(s < 0)
    frac_abs_gt2 = np.mean(np.abs(s) > 2.0)
    frac_abs_gt4 = np.mean(np.abs(s) > 4.0)

    return {
        "Dataset_Group": name,
        "n": n,
        "mean_ddg": round(float(mean), 4),
        "median_ddg": round(float(med), 4),
        "std_ddg": round(float(sd), 4),
        "mad_ddg": round(float(mad), 4),
        "min_ddg": round(float(min_val), 4),
        "max_ddg": round(float(max_val), 4),
        "fraction_positive": round(float(frac_pos), 4),
        "fraction_negative": round(float(frac_neg), 4),
        "fraction_abs_gt_2": round(float(frac_abs_gt2), 4),
        "fraction_abs_gt_4": round(float(frac_abs_gt4), 4),
        "Notes": note
    }

def main():
    print("================================================================================")
    print("STAGE 3 - STEP 3: TARGET / ddG FORENSIC AUDIT & SOURCE CALIBRATION")
    print("================================================================================")

    out_dir = "results/stage3"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load Datasets
    # Raw NABE
    df_nabe = pd.read_csv("data/expanded/raw_nabe_dna.csv")
    # Raw PNBACE
    df_pnbace = pd.read_csv("data/expanded/raw_pnbace_dna.csv")
    df_sampdi = df_pnbace[df_pnbace['source'] == 'PNBACE_SAMPDI'].copy()
    # Raw DeepPNI
    df_deeppni = pd.read_csv("data/expanded/raw_deep_pni_dna.csv")
    # Pooled Expanded Training Set
    df_train_pool = pd.read_csv("data/expanded/expanded_train_pool.csv")
    # Frozen Benchmark
    df_bench = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")

    # 2. Build target_source_audit.csv
    audit_rows = []

    # Benchmark (ProNAB convention: ddG < 0 destabilizing)
    audit_rows.append(compute_dist_stats(
        df_bench['DeltaDeltaG'], "5. Frozen Benchmark (976)",
        "Standard ProNAB convention: ddG < 0 destabilizing, ddG > 0 stabilizing. 455 reverse pairs."
    ))

    # Pooled Expanded Training Set (Normalized)
    audit_rows.append(compute_dist_stats(
        df_train_pool['experimental_ddg_normalized'], "4. Pooled Expanded Set (1,180)",
        "Harmonized normalized ddG = -raw_ddg. External training pool."
    ))

    # NABE (Normalized & Raw)
    audit_rows.append(compute_dist_stats(
        df_nabe['experimental_ddg_normalized'], "1a. NABE (Normalized)",
        "Normalized ddG = -raw_ddg"
    ))
    audit_rows.append(compute_dist_stats(
        df_nabe['experimental_ddg_raw'], "1b. NABE (Raw)",
        "Raw database convention (positive = destabilizing)"
    ))

    # PNBACE / SAMPDI (Normalized & Raw)
    audit_rows.append(compute_dist_stats(
        df_pnbace['experimental_ddg_normalized'], "2a. PNBACE All (Normalized)",
        "Normalized ddG = -raw_ddg"
    ))
    audit_rows.append(compute_dist_stats(
        df_sampdi['experimental_ddg_normalized'], "2b. PNBACE SAMPDI-only (Normalized)",
        "Normalized ddG = -raw_ddg"
    ))
    audit_rows.append(compute_dist_stats(
        df_pnbace['experimental_ddg_raw'], "2c. PNBACE All (Raw)",
        "Raw database convention (positive = destabilizing)"
    ))

    # DeepPNI (Normalized & Raw)
    audit_rows.append(compute_dist_stats(
        df_deeppni['experimental_ddg_normalized'], "3a. DeepPNI (Normalized)",
        "Normalized ddG = -raw_ddg"
    ))
    audit_rows.append(compute_dist_stats(
        df_deeppni['experimental_ddg_raw'], "3b. DeepPNI (Raw)",
        "Raw database convention"
    ))

    # Subsets within Expanded Training Pool by source
    for src in df_train_pool['source'].unique():
        sub = df_train_pool[df_train_pool['source'] == src]
        audit_rows.append(compute_dist_stats(
            sub['experimental_ddg_normalized'], f"4-sub. Pool: {src} (Normalized)",
            f"Curated non-leaking subset in final pool (n={len(sub)})"
        ))

    df_target_audit = pd.DataFrame(audit_rows)
    target_audit_path = os.path.join(out_dir, "target_source_audit.csv")
    df_target_audit.to_csv(target_audit_path, index=False)
    print(f"[SAVED] Target source audit saved to: {target_audit_path}")
    print("\nTarget Distribution Summary:")
    print(df_target_audit[['Dataset_Group', 'n', 'mean_ddg', 'std_ddg', 'fraction_positive', 'fraction_negative']].to_string(index=False))

    # 3. Build source_calibration_audit.csv
    # Analyze pairwise overlap, measurement disagreement, offsets, and variances across sources
    print("\nAnalyzing source-specific calibration, offsets, and overlaps...")

    # Canonical keys for raw sources
    for df in [df_nabe, df_pnbace, df_deeppni]:
        df['canon_key'] = (
            df['pdb_id'].str.upper() + '_' +
            df['protein_chain'].astype(str) + '_' +
            df['residue_position'].astype(str) + '_' +
            df['wild_type'] + '_' +
            df['mutant']
        )
    df_bench['canon_key'] = (
        df_bench['PDB'].str.upper() + '_' +
        df_bench['PDB_Chain'].astype(str) + '_' +
        df_bench['PDB_Residue_Number'].astype(str) + '_' +
        df_bench['Dataset_WT'] + '_' +
        df_bench['Dataset_Mutant']
    )

    source_dfs = {
        "NABE": df_nabe.groupby('canon_key')['experimental_ddg_normalized'].mean().to_dict(),
        "PNBACE": df_pnbace.groupby('canon_key')['experimental_ddg_normalized'].mean().to_dict(),
        "DeepPNI": df_deeppni.groupby('canon_key')['experimental_ddg_normalized'].mean().to_dict(),
        "Benchmark": df_bench.groupby('canon_key')['DeltaDeltaG'].mean().to_dict()
    }

    pairs = [
        ("NABE", "PNBACE"),
        ("NABE", "DeepPNI"),
        ("PNBACE", "DeepPNI"),
        ("NABE", "Benchmark"),
        ("PNBACE", "Benchmark"),
        ("DeepPNI", "Benchmark")
    ]

    calib_rows = []
    for s1, s2 in pairs:
        d1 = source_dfs[s1]
        d2 = source_dfs[s2]
        common = set(d1.keys()).intersection(set(d2.keys()))
        n_comm = len(common)
        if n_comm > 0:
            v1 = np.array([d1[k] for k in common])
            v2 = np.array([d2[k] for k in common])
            diff = v1 - v2
            abs_diff = np.abs(diff)
            r, p_val = stats.pearsonr(v1, v2) if n_comm > 2 else (np.nan, np.nan)
            rho, _ = stats.spearmanr(v1, v2) if n_comm > 2 else (np.nan, np.nan)
            mean_offset = np.mean(diff)
            median_offset = np.median(diff)
            std_diff = np.std(diff, ddof=1) if n_comm > 1 else 0.0
            mae_between = np.mean(abs_diff)
            scale_ratio = np.std(v1) / max(1e-6, np.std(v2))

            # Linear fit: v1 = slope * v2 + intercept
            if n_comm > 2 and np.std(v2) > 1e-6:
                slope, intercept, r_val, _, _ = stats.linregress(v2, v1)
            else:
                slope, intercept = 1.0, 0.0

            calib_rows.append({
                "Source_1": s1,
                "Source_2": s2,
                "Overlap_Count": n_comm,
                "Pearson_r": round(float(r), 4) if not np.isnan(r) else None,
                "Spearman_rho": round(float(rho), 4) if not np.isnan(rho) else None,
                "Mean_Offset_S1_minus_S2": round(float(mean_offset), 4),
                "Median_Offset_S1_minus_S2": round(float(median_offset), 4),
                "MAE_Disagreement": round(float(mae_between), 4),
                "SD_Disagreement": round(float(std_diff), 4),
                "Scale_Ratio_SD1_over_SD2": round(float(scale_ratio), 4),
                "Fitted_Slope_S1_on_S2": round(float(slope), 4),
                "Fitted_Intercept": round(float(intercept), 4),
                "Verdict": "Concordant" if (r > 0.85 and abs(mean_offset) < 0.25) else "Heterogeneous / Offset"
            })
        else:
            calib_rows.append({
                "Source_1": s1,
                "Source_2": s2,
                "Overlap_Count": 0,
                "Pearson_r": None,
                "Spearman_rho": None,
                "Mean_Offset_S1_minus_S2": None,
                "Median_Offset_S1_minus_S2": None,
                "MAE_Disagreement": None,
                "SD_Disagreement": None,
                "Scale_Ratio_SD1_over_SD2": None,
                "Fitted_Slope_S1_on_S2": None,
                "Fitted_Intercept": None,
                "Verdict": "No Overlap"
            })

    # Within-source duplicate variance in expanded training pool
    train_dups = df_train_pool[df_train_pool['measurement_count'] > 1]
    n_dups = len(train_dups)
    avg_std_dups = float(train_dups['measurement_std'].mean()) if n_dups > 0 else 0.0
    max_std_dups = float(train_dups['measurement_std'].max()) if n_dups > 0 else 0.0

    print(f"\nInternal Pool Measurement Duplicates: {n_dups} mutations have multiple measurements.")
    print(f"  Mean replicate standard deviation: {avg_std_dups:.4f} kcal/mol (Max: {max_std_dups:.4f})")

    df_calib = pd.DataFrame(calib_rows)
    calib_path = os.path.join(out_dir, "source_calibration_audit.csv")
    df_calib.to_csv(calib_path, index=False)
    print(f"[SAVED] Source calibration audit saved to: {calib_path}")
    print("\nPairwise Source Calibration Summary:")
    print(df_calib[['Source_1', 'Source_2', 'Overlap_Count', 'Pearson_r', 'Mean_Offset_S1_minus_S2', 'MAE_Disagreement', 'Scale_Ratio_SD1_over_SD2']].to_string(index=False))

    print("\nStep 3 complete successfully.")

if __name__ == '__main__':
    main()
