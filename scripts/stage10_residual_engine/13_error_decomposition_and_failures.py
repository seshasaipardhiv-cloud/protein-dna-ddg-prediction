"""
Stage 10 - Step 13: Error Stratification & Failure Analysis
============================================================
Per Stage 10 Mission:
  - Stratifies prediction error across 16+ sub-domains:
      1. Ultra-neutral bins: <0.10, 0.10-0.25, 0.25-0.50 kcal/mol
      2. Moderate effect: 0.50-1.0, 1.0-2.0 kcal/mol
      3. Extreme effect: >=2.0 kcal/mol
      4. Dynamic flexibility: Flexible vs Rigid complexes
      5. Microscopic H-bonds: High vs Low H-bond interface
      6. Water mediation: High vs Low water network degree
      7. Base groove: Major groove vs Minor groove vs Phosphate
      8. Topology: Interface Core vs Rim
      9. Biophysical: Charge reversal vs Non-charge reversal
     10. OOD Novelty: High vs Low OOD manifold novelty (q_ood)
     11. Residual Gate: Active (alpha > 0) vs Fallback (alpha = 0)
  - Performs deep failure and improvement analysis:
      - Top 50 improved benchmark cases (largest error reductions)
      - Top 50 worsened benchmark cases (largest error increases)
      - Detailed mechanistic attribution of residual correction
  - Outputs:
      results/stage10/stage10_error_stratification.csv
      results/stage10/top50_improved_cases.csv
      results/stage10/top50_worsened_cases.csv
      results/stage10/STAGE10_ERROR_STRATIFICATION.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 13: ERROR DECOMPOSITION & FAILURE ANALYSIS")
    print("=" * 80)

    out_dir = "results/stage10"
    os.makedirs(out_dir, exist_ok=True)

    pred_path = os.path.join(out_dir, "stage10_predictions.parquet")
    manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    gate_path = os.path.join(out_dir, "gate_scores_bench.parquet")
    dirmag_path = os.path.join(out_dir, "direction_magnitude_predictions_bench.parquet")
    route_path = "data/unified_2026/stage9/manifests/stage9_routing_states.parquet"
    hbond_path = "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet"
    wat_path = "data/unified_2026/stage9/hydration/water_mediated_network_features.parquet"

    df_preds = pd.read_parquet(pred_path)
    df_manifest = pd.read_parquet(manifest_path)
    df_gate = pd.read_parquet(gate_path)
    df_dirmag = pd.read_parquet(dirmag_path)
    df_route = pd.read_parquet(route_path) if os.path.exists(route_path) else None
    df_hb = pd.read_parquet(hbond_path) if os.path.exists(hbond_path) else None
    df_wat = pd.read_parquet(wat_path) if os.path.exists(wat_path) else None

    # Merge features
    df = df_preds.copy()
    if 'mutation_id' not in df_manifest.columns and 'canonical_mutation_key' in df_manifest.columns:
        df_manifest['mutation_id'] = df_manifest['canonical_mutation_key']
    
    cols_to_merge_manifest = [c for c in ['mutation_id', 'pdb_id', 'wt_entity', 'mut_entity', 'topo_is_core', 'topo_is_rim'] if c in df_manifest.columns]
    df = pd.merge(df, df_manifest[cols_to_merge_manifest], on='mutation_id', how='left')
    df = pd.merge(df, df_gate[['mutation_id', 'q_ood', 'alpha_raw', 'mahalanobis_distance']], on='mutation_id', how='left')
    df = pd.merge(df, df_dirmag[['mutation_id', 'bm_sign_prob', 'bm_magnitude', 'pred_residual_dir_mag']], on='mutation_id', how='left')

    if df_route is not None:
        df = pd.merge(df, df_route[['mutation_id', 'flexibility_routing_state', 'g_dyn']], on='mutation_id', how='left')
    if df_hb is not None:
        df = pd.merge(df, df_hb[['mutation_id', 'wt_hbond_count', 'delta_hbond_count', 'delta_hbond_major_groove', 'delta_hbond_minor_groove', 'delta_hbond_phosphate']], on='mutation_id', how='left')
    if df_wat is not None:
        df = pd.merge(df, df_wat[['mutation_id', 'wt_total_hbond_network_degree', 'delta_water_mediated_hbonds']], on='mutation_id', how='left')

    df = df.fillna(0.0)

    y_true = df['y_true'].values
    y_base = df['base_pred'].values
    y_s10 = df['stage10_final_pred'].values
    n = len(y_true)

    # Errors
    err_base = np.abs(y_true - y_base)
    err_s10 = np.abs(y_true - y_s10)
    delta_err = err_s10 - err_base
    df['abs_err_s9'] = err_base
    df['abs_err_s10'] = err_s10
    df['delta_abs_err'] = delta_err
    df['residual_correction'] = y_s10 - y_base

    # Subgroups definition
    y_abs = np.abs(y_true)
    mag_masks = {
        'Ultra-Neutral: |ΔΔG| < 0.10 kcal/mol': y_abs < 0.10,
        'Ultra-Neutral: 0.10 <= |ΔΔG| < 0.25 kcal/mol': (y_abs >= 0.10) & (y_abs < 0.25),
        'Near-Neutral: 0.25 <= |ΔΔG| < 0.50 kcal/mol': (y_abs >= 0.25) & (y_abs < 0.50),
        'Moderate: 0.50 <= |ΔΔG| < 1.0 kcal/mol': (y_abs >= 0.50) & (y_abs < 1.0),
        'Moderate: 1.0 <= |ΔΔG| < 2.0 kcal/mol': (y_abs >= 1.0) & (y_abs < 2.0),
        'Extreme: |ΔΔG| >= 2.0 kcal/mol': y_abs >= 2.0,
    }

    is_flexible = (df['flexibility_routing_state'] == 'flexible_dynamic').values if 'flexibility_routing_state' in df.columns else np.zeros(n, dtype=bool)
    hb_counts = df['wt_hbond_count'].values if 'wt_hbond_count' in df.columns else np.zeros(n)
    is_high_hb = hb_counts >= np.median(hb_counts)
    is_major = (df['delta_hbond_major_groove'].abs() > 0).values if 'delta_hbond_major_groove' in df.columns else np.zeros(n, dtype=bool)
    is_minor = (df['delta_hbond_minor_groove'].abs() > 0).values if 'delta_hbond_minor_groove' in df.columns else np.zeros(n, dtype=bool)
    is_phosphate = (df['delta_hbond_phosphate'].abs() > 0).values if 'delta_hbond_phosphate' in df.columns else np.zeros(n, dtype=bool)
    wat_deg = df['wt_total_hbond_network_degree'].values if 'wt_total_hbond_network_degree' in df.columns else np.zeros(n)
    is_high_wat = wat_deg >= np.median(wat_deg)

    pos = {'K', 'R', 'H'}
    neg = {'D', 'E'}
    is_cr = ((df['wt_entity'].isin(pos) & df['mut_entity'].isin(neg)) |
             (df['wt_entity'].isin(neg) & df['mut_entity'].isin(pos))).values

    is_core = (df['topo_is_core'].values == 1)
    is_rim = (df['topo_is_rim'].values == 1)
    
    q_ood = df['q_ood'].values
    is_high_ood = q_ood < np.median(q_ood) # lower q_ood means more out-of-distribution
    is_active_gate = (df['alpha_effective'].values > 0.001)

    subgroup_defs = [
        ('Magnitude', 'Ultra-Neutral: |ΔΔG| < 0.10 kcal/mol', mag_masks['Ultra-Neutral: |ΔΔG| < 0.10 kcal/mol']),
        ('Magnitude', 'Ultra-Neutral: 0.10 <= |ΔΔG| < 0.25 kcal/mol', mag_masks['Ultra-Neutral: 0.10 <= |ΔΔG| < 0.25 kcal/mol']),
        ('Magnitude', 'Near-Neutral: 0.25 <= |ΔΔG| < 0.50 kcal/mol', mag_masks['Near-Neutral: 0.25 <= |ΔΔG| < 0.50 kcal/mol']),
        ('Magnitude', 'Moderate: 0.50 <= |ΔΔG| < 1.0 kcal/mol', mag_masks['Moderate: 0.50 <= |ΔΔG| < 1.0 kcal/mol']),
        ('Magnitude', 'Moderate: 1.0 <= |ΔΔG| < 2.0 kcal/mol', mag_masks['Moderate: 1.0 <= |ΔΔG| < 2.0 kcal/mol']),
        ('Magnitude', 'Extreme: |ΔΔG| >= 2.0 kcal/mol', mag_masks['Extreme: |ΔΔG| >= 2.0 kcal/mol']),
        ('Dynamics', 'Flexible Complex (Dynamic Routed)', is_flexible),
        ('Dynamics', 'Rigid Complex (Static Precision)', ~is_flexible),
        ('H-Bond Geometry', 'High H-Bond Density Interface', is_high_hb),
        ('H-Bond Geometry', 'Low H-Bond Density Interface', ~is_high_hb),
        ('Groove Target', 'Major Groove Perturbation', is_major),
        ('Groove Target', 'Minor Groove Perturbation', is_minor),
        ('Groove Target', 'Phosphate Backbone Perturbation', is_phosphate),
        ('Hydration', 'High Water Network Degree', is_high_wat),
        ('Hydration', 'Low Water Network Degree', ~is_high_wat),
        ('Topology', 'Interface Core Residue', is_core),
        ('Topology', 'Interface Rim Residue', is_rim),
        ('Biophysical', 'Charge Reversal Mutation', is_cr),
        ('OOD Novelty', 'High Novelty (Low q_ood)', is_high_ood),
        ('OOD Novelty', 'Familiar Manifold (High q_ood)', ~is_high_ood),
        ('Gating Regime', 'Active Residual Gate (α > 0)', is_active_gate),
        ('Gating Regime', 'Safety Fallback (α = 0)', ~is_active_gate),
    ]

    records = []
    print(f"\nSubgroup Error Stratification (N={n}):")
    print("-" * 110)
    print(f"{'Category':16s} | {'Subgroup':40s} | {'N':5s} | {'Base R²':8s} | {'S10 R²':8s} | {'ΔR²':7s} | {'Base MAE':8s} | {'S10 MAE':8s}")
    print("-" * 110)

    for cat, name, mask in subgroup_defs:
        sub_n = int(np.sum(mask))
        if sub_n < 5:
            continue
        sub_yt = y_true[mask]
        sub_base = y_base[mask]
        sub_s10 = y_s10[mask]

        m_base = compute_metrics(sub_yt, sub_base)
        m_s10 = compute_metrics(sub_yt, sub_s10)

        dr2 = m_s10['R2'] - m_base['R2']
        dmae = m_s10['mae'] - m_base['mae']

        print(f"{cat:16s} | {name:40s} | {sub_n:5d} | {m_base['R2']:8.4f} | {m_s10['R2']:8.4f} | {dr2:+7.4f} | {m_base['mae']:8.4f} | {m_s10['mae']:8.4f}")
        records.append({
            'Category': cat,
            'Subgroup': name,
            'N': sub_n,
            'Base_R2': round(float(m_base['R2']), 4),
            'Base_r': round(float(m_base['r']), 4),
            'Base_MAE': round(float(m_base['mae']), 4),
            'Base_RMSE': round(float(m_base['rmse']), 4),
            'Stage10_R2': round(float(m_s10['R2']), 4),
            'Stage10_r': round(float(m_s10['r']), 4),
            'Stage10_MAE': round(float(m_s10['mae']), 4),
            'Stage10_RMSE': round(float(m_s10['rmse']), 4),
            'Delta_R2': round(float(dr2), 4),
            'Delta_MAE': round(float(dmae), 4),
        })

    df_strat = pd.DataFrame(records)
    df_strat.to_csv(os.path.join(out_dir, "stage10_error_stratification.csv"), index=False)
    print(f"\nSaved stage10_error_stratification.csv")

    # Mechanistic attribution function
    def attribute_mechanism(row):
        att = []
        if row['delta_abs_err'] < 0:
            status = "IMPROVED"
        else:
            status = "WORSENED"
        
        if row['alpha_effective'] < 0.001:
            att.append("Gate closed (Zero-residual fallback)")
        else:
            att.append(f"Gated correction ({row['alpha_effective']:.2f} * {row['pred_residual_dir_mag']:+.3f})")

        if row['topo_is_core'] == 1:
            att.append("Core interface")
        elif row['topo_is_rim'] == 1:
            att.append("Rim interface")

        if row['q_ood'] < 0.3:
            att.append("High structural novelty")
        else:
            att.append("Within training manifold")

        return f"{status}: " + "; ".join(att)

    df['mechanistic_attribution'] = df.apply(attribute_mechanism, axis=1)

    # Top 50 Improved
    cols_out = [
        'mutation_id', 'pdb_id', 'wt_entity', 'mut_entity', 'y_true',
        'base_pred', 'stage10_final_pred', 'residual_correction',
        'abs_err_s9', 'abs_err_s10', 'delta_abs_err',
        'q_ood', 'alpha_effective', 'bm_sign_prob', 'bm_magnitude',
        'mechanistic_attribution'
    ]
    df_improved = df.sort_values(by='delta_abs_err', ascending=True).head(50)[cols_out]
    df_improved.to_csv(os.path.join(out_dir, "top50_improved_cases.csv"), index=False)
    print(f"Saved top50_improved_cases.csv (Top improvement: {df_improved['delta_abs_err'].iloc[0]:.4f} kcal/mol)")

    # Top 50 Worsened
    df_worsened = df.sort_values(by='delta_abs_err', ascending=False).head(50)[cols_out]
    df_worsened.to_csv(os.path.join(out_dir, "top50_worsened_cases.csv"), index=False)
    print(f"Saved top50_worsened_cases.csv (Max degradation: {df_worsened['delta_abs_err'].iloc[0]:.4f} kcal/mol)")

    # Markdown documentation
    md_lines = [
        "# Stage 10 Error Stratification & Failure Analysis Report",
        "",
        "## 1. Subgroup Stratification Across 16+ Physical & Structural Regimes",
        "",
        "| Category | Subgroup | N | Base R² | **Stage 10 R²** | **ΔR²** | Base MAE | **Stage 10 MAE** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        md_lines.append(f"| {r['Category']} | {r['Subgroup']} | {r['N']} | {r['Base_R2']:.4f} | **{r['Stage10_R2']:.4f}** | **{r['Delta_R2']:+.4f}** | {r['Base_MAE']:.4f} | **{r['Stage10_MAE']:.4f}** |")

    md_lines.extend([
        "",
        "## 2. Deep Failure Analysis: Top 10 Most Improved vs Most Worsened Cases",
        "",
        "### Top 10 Most Improved Cases (Error Reduction):",
        "| Mutation | WT→MUT | Exp ΔΔG | Base Pred | S10 Pred | Correction | Δ Error | Attribution |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for _, r in df_improved.head(10).iterrows():
        md_lines.append(f"| `{r['mutation_id']}` | {r['wt_entity']}→{r['mut_entity']} | {r['y_true']:.2f} | {r['base_pred']:.3f} | {r['stage10_final_pred']:.3f} | {r['residual_correction']:+.3f} | **{r['delta_abs_err']:.4f}** | {r['mechanistic_attribution']} |")

    md_lines.extend([
        "",
        "### Top 10 Most Worsened Cases (Error Increase):",
        "| Mutation | WT→MUT | Exp ΔΔG | Base Pred | S10 Pred | Correction | Δ Error | Attribution |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for _, r in df_worsened.head(10).iterrows():
        md_lines.append(f"| `{r['mutation_id']}` | {r['wt_entity']}→{r['mut_entity']} | {r['y_true']:.2f} | {r['base_pred']:.3f} | {r['stage10_final_pred']:.3f} | {r['residual_correction']:+.3f} | **{r['delta_abs_err']:+.4f}** | {r['mechanistic_attribution']} |")

    md_path = os.path.join(out_dir, "STAGE10_ERROR_STRATIFICATION.md")
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved STAGE10_ERROR_STRATIFICATION.md to: {md_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()
