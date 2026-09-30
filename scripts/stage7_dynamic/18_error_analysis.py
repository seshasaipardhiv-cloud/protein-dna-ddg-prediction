"""
Stage 7 - Step 19: Comprehensive Sub-Domain Error Stratification
================================================================
Per Section 36:
  Stratifies error across:
    1. Magnitude bins: <0.25, 0.25-0.5, 0.5-1, 1-2, >=2 kcal/mol
    2. Biophysical: Charge reversal vs Non-charge reversal
    3. Topology: Interface vs Non-interface residues
    4. Epistemic: High vs Low uncertainty
    5. Novelty: High vs Low covariate novelty
    6. Flexibility: High vs Low conformational flexibility (RMSF)

Outputs:
  results/stage7_dynamic/error_stratification.csv
  results/stage7_dynamic/ERROR_STRATIFICATION_REPORT.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 19: COMPREHENSIVE SUB-DOMAIN ERROR STRATIFICATION")
    print("=" * 80)

    out_dir = "results/stage7_dynamic"
    bm_pred_path = os.path.join(out_dir, "stage7_benchmark_predictions.parquet")
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    novelty_path = "results/stage6_r2_recovery/mutation_novelty_scores.parquet"
    qc_path = os.path.join(out_dir, "dynamic_qc.csv")

    df_preds = pd.read_parquet(bm_pred_path)
    df_manifest = pd.read_parquet(bm_manifest_path)
    df_nov = pd.read_parquet(novelty_path) if os.path.exists(novelty_path) else None
    df_qc = pd.read_csv(qc_path) if os.path.exists(qc_path) else None

    y_true = df_preds['y_true'].values
    y_pred = df_preds['pred_s7_final_moe'].values if 'pred_s7_final_moe' in df_preds.columns else df_preds['pred_s7_full_fusion'].values
    n = len(y_true)

    # 1. Magnitude Strata
    y_abs = np.abs(y_true)
    mag_masks = {
        '|ΔΔG| < 0.25 kcal/mol': y_abs < 0.25,
        '0.25 <= |ΔΔG| < 0.5 kcal/mol': (y_abs >= 0.25) & (y_abs < 0.5),
        '0.5 <= |ΔΔG| < 1.0 kcal/mol': (y_abs >= 0.5) & (y_abs < 1.0),
        '1.0 <= |ΔΔG| < 2.0 kcal/mol': (y_abs >= 1.0) & (y_abs < 2.0),
        '|ΔΔG| >= 2.0 kcal/mol': y_abs >= 2.0,
    }

    # 2. Biophysical & Topological Strata
    pos = {'K', 'R', 'H'}
    neg = {'D', 'E'}
    is_cr = ((df_manifest['wt_entity'].isin(pos) & df_manifest['mut_entity'].isin(neg)) |
             (df_manifest['wt_entity'].isin(neg) & df_manifest['mut_entity'].isin(pos))).values

    is_interface = ((df_manifest['topo_is_rim'].fillna(0).values == 1) |
                    (df_manifest['topo_is_core'].fillna(0).values == 1))

    # 3. Novelty & Epistemic Uncertainty
    if df_nov is not None and 'covariate_novelty' in df_nov.columns:
        nov_scores = df_nov['covariate_novelty'].values
        is_high_nov = nov_scores >= np.median(nov_scores)
    else:
        is_high_nov = np.zeros(n, dtype=bool)

    # Prediction disagreement uncertainty across Stage 7 candidates
    cand_matrix = np.column_stack([
        df_preds['pred_s7_static_cond'].values,
        df_preds['pred_s7_dyn_phys'].values,
        df_preds['pred_s7_dyn_cnn'].values,
        df_preds['pred_s7_full_fusion'].values
    ])
    unc = np.std(cand_matrix, axis=1)
    is_high_unc = unc >= np.median(unc)

    # 4. Conformational Flexibility
    if df_qc is not None and 'wt_mean_rmsf_A' in df_qc.columns:
        # Match by mutation_id
        qc_map = dict(zip(df_qc['mutation_id'], df_qc['wt_mean_rmsf_A']))
        rmsf_vals = np.array([qc_map.get(m, 0.05) for m in df_preds['mutation_id'] if 'mutation_id' in df_preds.columns] if 'mutation_id' in df_preds.columns else [0.05]*n)
        is_high_flex = rmsf_vals >= np.median(rmsf_vals)
    else:
        is_high_flex = np.zeros(n, dtype=bool)

    groups = [
        ('Magnitude', '|ΔΔG| < 0.25 kcal/mol', mag_masks['|ΔΔG| < 0.25 kcal/mol']),
        ('Magnitude', '0.25 <= |ΔΔG| < 0.5 kcal/mol', mag_masks['0.25 <= |ΔΔG| < 0.5 kcal/mol']),
        ('Magnitude', '0.5 <= |ΔΔG| < 1.0 kcal/mol', mag_masks['0.5 <= |ΔΔG| < 1.0 kcal/mol']),
        ('Magnitude', '1.0 <= |ΔΔG| < 2.0 kcal/mol', mag_masks['1.0 <= |ΔΔG| < 2.0 kcal/mol']),
        ('Magnitude', '|ΔΔG| >= 2.0 kcal/mol', mag_masks['|ΔΔG| >= 2.0 kcal/mol']),
        ('Biophysical', 'Charge Reversal', is_cr),
        ('Biophysical', 'Non-Charge Reversal', ~is_cr),
        ('Topology', 'Interface Residue', is_interface),
        ('Topology', 'Non-Interface Residue', ~is_interface),
        ('Epistemic', 'High Uncertainty', is_high_unc),
        ('Epistemic', 'Low Uncertainty', ~is_high_unc),
        ('Novelty', 'High Novelty', is_high_nov),
        ('Novelty', 'Low Novelty', ~is_high_nov),
        ('Flexibility', 'High Flexibility (RMSF >= med)', is_high_flex),
        ('Flexibility', 'Low Flexibility (RMSF < med)', ~is_high_flex),
    ]

    records = []
    print(f"\nStratifying Stage 7 Final Model across {len(groups)} strata:")
    print("-" * 95)
    print(f"{'Category':14s} | {'Stratum':32s} | {'N':4s} | {'R²':7s} | {'r':6s} | {'MAE':6s} | {'RMSE':6s}")
    print("-" * 95)

    for cat, name, mask in groups:
        sub_n = int(np.sum(mask))
        if sub_n > 1:
            m = compute_metrics(y_true[mask], y_pred[mask])
            records.append({
                'category': cat,
                'stratum': name,
                'n': sub_n,
                'R2': round(float(m['R2']), 4),
                'Pearson': round(float(m['r']), 4),
                'MAE': round(float(m['mae']), 4),
                'RMSE': round(float(m['rmse']), 4)
            })
            print(f"{cat:14s} | {name:32s} | {sub_n:4d} | {m['R2']:7.4f} | {m['r']:6.4f} | {m['mae']:6.4f} | {m['rmse']:6.4f}")

    df_strat = pd.DataFrame(records)
    csv_out = os.path.join(out_dir, "error_stratification.csv")
    df_strat.to_csv(csv_out, index=False)
    print(f"\nSaved error stratification to: {csv_out}")

    # Generate Markdown Report
    md_lines = [
        "# Stage 7 Comprehensive Error Stratification Report (Section 36)",
        "",
        "| Category | Stratum | N | **Zero-shot R²** | Pearson r | MAE | RMSE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]
    for r in records:
        md_lines.append(f"| {r['category']} | {r['stratum']} | {r['n']} | **{r['R2']:.4f}** | {r['Pearson']:.4f} | {r['MAE']:.4f} | {r['RMSE']:.4f} |")

    md_report = "\n".join(md_lines) + "\n"
    report_path = os.path.join(out_dir, "ERROR_STRATIFICATION_REPORT.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(md_report)
    print(f"Saved report to: {report_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()
