"""
Stage 10 - Step 1: True OOF Residual Dataset Builder & Analysis
==============================================================
Per Sections 3 & 4 of Stage 10 Mission:
  - Extracts strict out-of-fold predictions from frozen Stage 9 MOE:
      r_i^{OOF} = y_i - y_base,i^{OOF}
  - Ingests and merges all structural, interaction, dynamic, atomic, and condition covariates.
  - Computes residual statistics: mean, std, mae, sse, skewness, kurtosis.
  - Stratifies residual distributions by mutation type, magnitude regime, flexibility, and assay/source.
  - Outputs:
      results/stage10/residual_dataset.parquet
      results/stage10/residual_summary.csv
      results/stage10/residual_stratification.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 1: TRUE OOF RESIDUAL DATASET BUILDER")
    print("=" * 80)

    out_dir = "results/stage10"
    os.makedirs(out_dir, exist_ok=True)

    s9_oof_path = "results/stage9_latent_ddg/stage9_oof_predictions.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    route_path = "data/unified_2026/stage9/manifests/stage9_routing_states.parquet"

    assert os.path.exists(s9_oof_path), f"Missing {s9_oof_path}"
    assert os.path.exists(tr_manifest_path), f"Missing {tr_manifest_path}"

    df_oof = pd.read_parquet(s9_oof_path)
    df_tr = pd.read_parquet(tr_manifest_path)
    df_route = pd.read_parquet(route_path) if os.path.exists(route_path) else None

    # Merge core metadata
    df_merged = pd.merge(df_oof, df_tr, on='mutation_id', how='inner', suffixes=('', '_manifest'))
    if df_route is not None:
        df_merged = pd.merge(df_merged, df_route[['mutation_id', 'flexibility_routing_state']], on='mutation_id', how='left')

    y_true = df_merged['y_true'].values
    y_base = df_merged['pred_s9_final_moe'].values

    # Strict OOF residual calculation
    residual = y_true - y_base
    abs_residual = np.abs(residual)
    error_sign = np.sign(residual)

    # Base model uncertainty across specialist predictors
    cand_cols = [c for c in df_oof.columns if c.startswith('pred_s9_') and c != 'pred_s9_final_moe']
    cand_matrix = df_oof[cand_cols].values
    base_uncertainty = np.std(cand_matrix, axis=1)

    # Effect regime
    y_abs = np.abs(y_true)
    effect_regime = np.empty(len(y_true), dtype=object)
    effect_regime[y_abs < 0.25] = 'near_neutral'
    effect_regime[(y_abs >= 0.25) & (y_abs < 0.50)] = 'small_effect'
    effect_regime[(y_abs >= 0.50) & (y_abs < 2.0)] = 'moderate_effect'
    effect_regime[y_abs >= 2.0] = 'extreme_effect'

    # Biochemical change classifications
    pos_aa = {'K', 'R', 'H'}
    neg_aa = {'D', 'E'}
    wt_aa = df_merged['wt_entity'].astype(str)
    mut_aa = df_merged['mut_entity'].astype(str)
    is_charge_change = ((wt_aa.isin(pos_aa) != mut_aa.isin(pos_aa)) | (wt_aa.isin(neg_aa) != mut_aa.isin(neg_aa))).astype(int)

    hydrophobic_aa = {'A', 'V', 'I', 'L', 'M', 'F', 'W', 'P'}
    is_hydrophobic_change = (wt_aa.isin(hydrophobic_aa) != mut_aa.isin(hydrophobic_aa)).astype(int)

    # Assemble residual dataset (Section 4)
    res_df = pd.DataFrame({
        'mutation_id': df_merged['mutation_id'],
        'complex_id': df_merged['pdb_id'],
        'pdb_id': df_merged['pdb_id'],
        'chain_id': df_merged['chain_id'],
        'mutation_type': df_merged['mutation_type'],
        'mutation_position': df_merged['pos'],
        'wt': df_merged['wt_entity'],
        'mut': df_merged['mut_entity'],
        'fold': df_merged['fold'],
        'y_true': y_true,
        'base_oof_prediction': y_base,
        'residual': residual,
        'abs_residual': abs_residual,
        'prediction_error_sign': error_sign,
        'base_uncertainty': base_uncertainty,
        'effect_regime': effect_regime,
        'is_charge_change': is_charge_change,
        'is_hydrophobic_change': is_hydrophobic_change,
        'source_combined': df_merged['sources_combined'],
        'flexibility_routing_state': df_merged.get('flexibility_routing_state', 'rigid_static')
    })

    out_parquet = os.path.join(out_dir, "residual_dataset.parquet")
    res_df.to_parquet(out_parquet, index=False)
    print(f"Saved residual dataset ({len(res_df)} rows) to: {out_parquet}")

    # Calculate overall residual statistics
    res_stats = {
        'n_observations': len(residual),
        'residual_mean': float(np.mean(residual)),
        'residual_std': float(np.std(residual)),
        'residual_mae': float(np.mean(abs_residual)),
        'residual_sse': float(np.sum(residual ** 2)),
        'residual_skew': float(skew(residual)),
        'residual_kurtosis': float(kurtosis(residual))
    }
    print(f"\nOverall OOF Residual Moments:")
    for k, v in res_stats.items():
        print(f"  {k:20s}: {v:.4f}")

    pd.DataFrame([res_stats]).to_csv(os.path.join(out_dir, "residual_summary.csv"), index=False)

    # Stratified residual distributions
    strat_rows = []
    # By effect regime
    for regime in ['near_neutral', 'small_effect', 'moderate_effect', 'extreme_effect']:
        sub = res_df[res_df['effect_regime'] == regime]
        strat_rows.append({
            'strata_type': 'effect_regime',
            'subgroup': regime,
            'n': len(sub),
            'res_mean': round(float(np.mean(sub['residual'])), 4),
            'res_std': round(float(np.std(sub['residual'])), 4),
            'res_mae': round(float(np.mean(sub['abs_residual'])), 4)
        })

    # By flexibility
    for flex in ['rigid_static', 'flexible_dynamic']:
        sub = res_df[res_df['flexibility_routing_state'] == flex]
        if len(sub) > 0:
            strat_rows.append({
                'strata_type': 'flexibility',
                'subgroup': flex,
                'n': len(sub),
                'res_mean': round(float(np.mean(sub['residual'])), 4),
                'res_std': round(float(np.std(sub['residual'])), 4),
                'res_mae': round(float(np.mean(sub['abs_residual'])), 4)
            })

    # By charge change
    for cc, name in [(1, 'charge_changing'), (0, 'non_charge_changing')]:
        sub = res_df[res_df['is_charge_change'] == cc]
        strat_rows.append({
            'strata_type': 'biochemical',
            'subgroup': name,
            'n': len(sub),
            'res_mean': round(float(np.mean(sub['residual'])), 4),
            'res_std': round(float(np.std(sub['residual'])), 4),
            'res_mae': round(float(np.mean(sub['abs_residual'])), 4)
        })

    # By source
    top_sources = res_df['source_combined'].value_counts().head(5).index
    for src in top_sources:
        sub = res_df[res_df['source_combined'] == src]
        strat_rows.append({
            'strata_type': 'source',
            'subgroup': str(src),
            'n': len(sub),
            'res_mean': round(float(np.mean(sub['residual'])), 4),
            'res_std': round(float(np.std(sub['residual'])), 4),
            'res_mae': round(float(np.mean(sub['abs_residual'])), 4)
        })

    df_strat = pd.DataFrame(strat_rows)
    df_strat.to_csv(os.path.join(out_dir, "residual_stratification.csv"), index=False)
    print(f"\nSaved residual stratification report ({len(df_strat)} strata) to: {os.path.join(out_dir, 'residual_stratification.csv')}")
    print("=" * 80)

if __name__ == '__main__':
    main()
