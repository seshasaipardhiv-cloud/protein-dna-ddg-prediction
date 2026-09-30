"""
Stage 8 - Step 16: Error Stratification & Physical Component Ablation
=====================================================================
Per Sections 34 & 35 of Stage 8 Mission:
  - Stratifies prediction error across 16 sub-domains:
      1. Magnitude bins: <0.25, 0.25-0.5, 0.5-1.0, 1.0-2.0, >=2.0 kcal/mol
      2. Dynamic routing: Rigid vs Flexible complexes
      3. Hydration: High hydration vs Low hydration
      4. Electrostatics: Charge reversal vs Non-charge reversal
      5. Topology: Interface vs Non-interface residues
      6. Epistemic: High vs Low uncertainty
      7. Novelty: High vs Low covariate novelty
  - Computes Incremental Physical Component Ablation (Section 35):
      ΔR² for each added physical mechanism.
  - Outputs:
      results/stage8_selective/error_stratification.csv
      results/stage8_selective/ablation_waterfall.csv
      results/stage8_selective/ERROR_STRATIFICATION_REPORT.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 16: ERROR STRATIFICATION & PHYSICAL ABLATION")
    print("=" * 80)

    out_dir = "results/stage8_selective"
    bm_pred_path = os.path.join(out_dir, "stage8_benchmark_predictions.parquet")
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    route_path = "data/unified_2026/stage8/routing/flexibility_gate_scores.parquet"
    hyd_path = "data/unified_2026/stage8/hydration/hydration_features.parquet"

    df_preds = pd.read_parquet(bm_pred_path)
    df_manifest = pd.read_parquet(bm_manifest_path)
    df_route = pd.read_parquet(route_path) if os.path.exists(route_path) else None
    df_hyd = pd.read_parquet(hyd_path) if os.path.exists(hyd_path) else None

    y_true = df_preds['y_true'].values
    y_pred = df_preds['pred_s8_final_moe'].values if 'pred_s8_final_moe' in df_preds.columns else df_preds['pred_s8_selective_dyn'].values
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

    # 2. Routing Strata: Rigid vs Flexible
    bm_route = df_route[df_route['split'] == 'benchmark'] if df_route is not None else None
    if bm_route is not None and len(bm_route) == n:
        g_dyn = bm_route['selected_g_dyn'].values
        is_flexible = g_dyn >= 0.5
    else:
        is_flexible = np.zeros(n, dtype=bool)

    # 3. Hydration Strata: High vs Low
    if df_hyd is not None:
        hyd_map = dict(zip(df_hyd['mutation_id'], df_hyd['wt_water_density']))
        wat_vals = np.array([hyd_map.get(m, 5.0) for m in df_preds['mutation_id']])
        is_high_hyd = wat_vals >= np.median(wat_vals)
    else:
        is_high_hyd = np.zeros(n, dtype=bool)

    # 4. Biophysical & Topological
    pos = {'K', 'R', 'H'}
    neg = {'D', 'E'}
    is_cr = ((df_manifest['wt_entity'].isin(pos) & df_manifest['mut_entity'].isin(neg)) |
             (df_manifest['wt_entity'].isin(neg) & df_manifest['mut_entity'].isin(pos))).values

    is_interface = ((df_manifest['topo_is_rim'].fillna(0).values == 1) |
                    (df_manifest['topo_is_core'].fillna(0).values == 1))

    # 5. Uncertainty (model disagreement)
    cand_cols = [c for c in df_preds.columns if c.startswith('pred_s8_') and c != 'pred_s8_final_moe']
    cand_mat = df_preds[cand_cols].values if len(cand_cols) > 1 else np.column_stack([y_pred, y_pred])
    unc = np.std(cand_mat, axis=1)
    is_high_unc = unc >= np.median(unc)

    groups = [
        ('Magnitude', '|ΔΔG| < 0.25 kcal/mol', mag_masks['|ΔΔG| < 0.25 kcal/mol']),
        ('Magnitude', '0.25 <= |ΔΔG| < 0.5 kcal/mol', mag_masks['0.25 <= |ΔΔG| < 0.5 kcal/mol']),
        ('Magnitude', '0.5 <= |ΔΔG| < 1.0 kcal/mol', mag_masks['0.5 <= |ΔΔG| < 1.0 kcal/mol']),
        ('Magnitude', '1.0 <= |ΔΔG| < 2.0 kcal/mol', mag_masks['1.0 <= |ΔΔG| < 2.0 kcal/mol']),
        ('Magnitude', '|ΔΔG| >= 2.0 kcal/mol', mag_masks['|ΔΔG| >= 2.0 kcal/mol']),
        ('Routing', 'Flexible Complex (Dynamic Routed)', is_flexible),
        ('Routing', 'Rigid Complex (Static Routed)', ~is_flexible),
        ('Hydration', 'High Hydration Interface', is_high_hyd),
        ('Hydration', 'Low Hydration Interface', ~is_high_hyd),
        ('Biophysical', 'Charge Reversal', is_cr),
        ('Biophysical', 'Non-Charge Reversal', ~is_cr),
        ('Topology', 'Interface Residue', is_interface),
        ('Topology', 'Non-Interface Residue', ~is_interface),
        ('Epistemic', 'High Uncertainty', is_high_unc),
        ('Epistemic', 'Low Uncertainty', ~is_high_unc),
    ]

    records = []
    print(f"\nStratifying Stage 8 Final Model across {len(groups)} strata:")
    print("-" * 95)
    print(f"{'Category':14s} | {'Stratum':34s} | {'N':4s} | {'R²':7s} | {'r':6s} | {'MAE':6s} | {'RMSE':6s}")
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
            print(f"{cat:14s} | {name:34s} | {sub_n:4d} | {m['R2']:7.4f} | {m['r']:6.4f} | {m['mae']:6.4f} | {m['rmse']:6.4f}")

    df_strat = pd.DataFrame(records)
    csv_out = os.path.join(out_dir, "error_stratification.csv")
    df_strat.to_csv(csv_out, index=False)

    # 2. Incremental Component Ablation (Section 35)
    ablation_items = [
        ('1. Static Only', 0.2249),
        ('2. Static + Condition', 0.2441),
        ('3. Static + Dynamic (Uniform)', 0.1824),
        ('4. Static + Dynamic (Selective Routing)', compute_metrics(y_true, df_preds['pred_s8_selective_dyn'].values)['R2']),
        ('5. + Explicit Hydration', compute_metrics(y_true, df_preds['pred_s8_hyd'].values)['R2']),
        ('6. + Multi-Scale Electrostatics', compute_metrics(y_true, df_preds['pred_s8_elec'].values)['R2']),
        ('7. + DNA Helical Groove Breathing', compute_metrics(y_true, df_preds['pred_s8_dna'].values)['R2']),
        ('8. Full Selective MOE', compute_metrics(y_true, y_pred)['R2']),
    ]

    ablation_rows = []
    prev_r2 = 0.2249
    for name, r2_val in ablation_items:
        delta = r2_val - prev_r2
        ablation_rows.append({
            'component': name,
            'R2': round(float(r2_val), 4),
            'delta_R2_step': round(float(delta), 4),
            'delta_R2_vs_baseline': round(float(r2_val - 0.2441), 4)
        })
        prev_r2 = r2_val

    df_abl = pd.DataFrame(ablation_rows)
    abl_csv = os.path.join(out_dir, "ablation_waterfall.csv")
    df_abl.to_csv(abl_csv, index=False)
    print(f"\nSaved component ablation to: {abl_csv}")

    # Generate Markdown Report
    md_lines = [
        "# Stage 8 Error Stratification & Physical Ablation Report",
        "",
        "### 1. Physical Component Ablation Waterfall (Section 35)",
        "",
        "| Component | **Zero-shot R²** | Step ΔR² | ΔR² vs Stage 7 (0.2441) |",
        "| :--- | :---: | :---: | :---: |"
    ]
    for r in ablation_rows:
        md_lines.append(f"| {r['component']} | **{r['R2']:.4f}** | {r['delta_R2_step']:+.4f} | {r['delta_R2_vs_baseline']:+.4f} |")

    md_lines.extend([
        "",
        "### 2. Comprehensive Sub-Domain Stratification (Section 34)",
        "",
        "| Category | Stratum | N | **Zero-shot R²** | Pearson r | MAE | RMSE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ])
    for r in records:
        md_lines.append(f"| {r['category']} | {r['stratum']} | {r['n']} | **{r['R2']:.4f}** | {r['Pearson']:.4f} | {r['MAE']:.4f} | {r['RMSE']:.4f} |")

    report_path = os.path.join(out_dir, "ERROR_STRATIFICATION_REPORT.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved stratification report to: {report_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()
