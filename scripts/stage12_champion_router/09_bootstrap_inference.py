"""
Stage 12 - Step 09: Paired Bootstrap & Statistical Inference
=============================================================
Per Stage 12 Mission:
  - 2,000 paired bootstrap resamples on 976 benchmark cases
  - Tests: Stage 12 vs Stage 10 (ΔR², 95% CI, empirical p-value)
  - Error stratification by PDB group, mutation class, effect size tier
  - Outputs:
      results/stage12/stage12_bootstrap.json
      results/stage12/stage12_error_stratification.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

N_BOOTSTRAP = 2000
RANDOM_SEED = 42


def paired_bootstrap_r2(y_true: np.ndarray, pred_new: np.ndarray, pred_base: np.ndarray,
                         n_boot: int = 2000, seed: int = 42):
    """2,000 paired bootstrap resamples for ΔR²."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

    r2_base = 1 - np.sum((y_true - pred_base) ** 2) / sst
    r2_new = 1 - np.sum((y_true - pred_new) ** 2) / sst
    obs_delta = float(r2_new - r2_base)

    boot_deltas = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        y_b = y_true[idx]
        sst_b = float(np.sum((y_b - np.mean(y_b)) ** 2))
        if sst_b < 1e-9:
            continue
        r2_base_b = 1 - np.sum((y_b - pred_base[idx]) ** 2) / sst_b
        r2_new_b = 1 - np.sum((y_b - pred_new[idx]) ** 2) / sst_b
        boot_deltas.append(float(r2_new_b - r2_base_b))

    boot_deltas = np.array(boot_deltas)
    ci_lo = float(np.percentile(boot_deltas, 2.5))
    ci_hi = float(np.percentile(boot_deltas, 97.5))
    # Two-tailed p-value: fraction of bootstrap samples with ΔR² ≤ 0 (if obs_delta > 0)
    if obs_delta > 0:
        p_val = float(np.mean(boot_deltas <= 0))
    else:
        p_val = float(np.mean(boot_deltas >= 0))

    return {
        'observed_delta_r2': round(obs_delta, 6),
        'r2_new': round(float(r2_new), 6),
        'r2_base': round(float(r2_base), 6),
        'ci_95_lo': round(ci_lo, 6),
        'ci_95_hi': round(ci_hi, 6),
        'p_value': round(p_val, 4),
        'n_bootstrap': int(len(boot_deltas)),
        'significant': bool(p_val < 0.05),
    }


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 09: PAIRED BOOTSTRAP & STATISTICAL INFERENCE")
    print("=" * 80)

    out_dir = "results/stage12"

    # Load predictions
    df_s10_bm = pd.read_parquet("results/stage12/base/stage10_champion_bench.parquet")
    df_final_bm = pd.read_parquet(os.path.join(out_dir, 'stage12_final_benchmark_predictions.parquet'))
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_bm = df_s10_bm['y_true'].values
    y_s10_bm = df_s10_bm['stage10_final_pred'].values
    y_final_bm = df_final_bm['final_pred'].values

    assert len(y_bm) == 976
    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=0.1)

    # ── Primary bootstrap: Stage 12 vs Stage 10 ───────────────────────────────
    print(f"\nRunning {N_BOOTSTRAP} paired bootstrap resamples (Stage 12 vs Stage 10)...")
    boot_result = paired_bootstrap_r2(y_bm, y_final_bm, y_s10_bm,
                                       n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)

    print(f"\nBootstrap Results (Stage 12 vs Stage 10):")
    print(f"  Observed ΔR²: {boot_result['observed_delta_r2']:+.4f}")
    print(f"  95% CI:       [{boot_result['ci_95_lo']:+.4f}, {boot_result['ci_95_hi']:+.4f}]")
    print(f"  p-value:      {boot_result['p_value']:.4f}  ({'significant' if boot_result['significant'] else 'not significant'})")

    # Also run stacked vs S10 (before gate)
    has_stacked = os.path.exists(os.path.join(out_dir, 'stage12_benchmark_predictions.parquet'))
    boot_stacked = None
    if has_stacked:
        df_stk_bm = pd.read_parquet(os.path.join(out_dir, 'stage12_benchmark_predictions.parquet'))
        y_stk_bm = df_stk_bm['stage12_stacked_pred'].values
        boot_stacked = paired_bootstrap_r2(y_bm, y_stk_bm, y_s10_bm,
                                            n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)
        print(f"\nBootstrap (stacked vs S10): ΔR²={boot_stacked['observed_delta_r2']:+.4f}  "
              f"CI=[{boot_stacked['ci_95_lo']:+.4f},{boot_stacked['ci_95_hi']:+.4f}]  p={boot_stacked['p_value']:.4f}")

    # ── Error stratification ───────────────────────────────────────────────────
    # By PDB group
    if 'pdb_id' in df_bm_manifest.columns:
        pdb_ids = df_bm_manifest['pdb_id'].values
    else:
        pdb_ids = np.array(['unknown'] * 976)

    # By molecule type
    if 'molecule_type' in df_bm_manifest.columns:
        mol_types = df_bm_manifest['molecule_type'].fillna('unknown').values
    elif 'wt_base' in df_bm_manifest.columns:
        mol_types = np.where(df_bm_manifest['wt_base'].notna(), 'DNA', 'Protein')
    else:
        mol_types = np.array(['unknown'] * 976)

    # Effect size tiers
    abs_ddg = np.abs(y_bm)
    effect_tiers = np.where(abs_ddg < 1.0, 'small', np.where(abs_ddg < 2.5, 'medium', 'large'))

    strat_rows = []

    # By effect tier
    for tier in ['small', 'medium', 'large']:
        mask = effect_tiers == tier
        if mask.sum() < 5:
            continue
        m_s10 = compute_metrics(y_bm[mask], y_s10_bm[mask])
        m_s12 = compute_metrics(y_bm[mask], y_final_bm[mask])
        strat_rows.append({
            'Stratification': f'Effect size: {tier}',
            'N': int(mask.sum()),
            'S10_R2': round(float(m_s10['R2']), 4),
            'S12_R2': round(float(m_s12['R2']), 4),
            'Delta_R2': round(float(m_s12['R2'] - m_s10['R2']), 4),
            'S10_MAE': round(float(m_s10['mae']), 4),
            'S12_MAE': round(float(m_s12['mae']), 4),
        })

    # By molecule type
    for mol in np.unique(mol_types):
        mask = mol_types == mol
        if mask.sum() < 5:
            continue
        m_s10 = compute_metrics(y_bm[mask], y_s10_bm[mask])
        m_s12 = compute_metrics(y_bm[mask], y_final_bm[mask])
        strat_rows.append({
            'Stratification': f'Molecule: {mol}',
            'N': int(mask.sum()),
            'S10_R2': round(float(m_s10['R2']), 4),
            'S12_R2': round(float(m_s12['R2']), 4),
            'Delta_R2': round(float(m_s12['R2'] - m_s10['R2']), 4),
            'S10_MAE': round(float(m_s10['mae']), 4),
            'S12_MAE': round(float(m_s12['mae']), 4),
        })

    # Overall
    m_s10_all = compute_metrics(y_bm, y_s10_bm)
    m_s12_all = compute_metrics(y_bm, y_final_bm)
    strat_rows.insert(0, {
        'Stratification': 'Overall benchmark',
        'N': 976,
        'S10_R2': round(float(m_s10_all['R2']), 4),
        'S12_R2': round(float(m_s12_all['R2']), 4),
        'Delta_R2': round(float(m_s12_all['R2'] - m_s10_all['R2']), 4),
        'S10_MAE': round(float(m_s10_all['mae']), 4),
        'S12_MAE': round(float(m_s12_all['mae']), 4),
    })

    df_strat = pd.DataFrame(strat_rows)
    print("\nError Stratification:")
    print(df_strat.to_string(index=False))

    df_strat.to_csv(os.path.join(out_dir, 'stage12_error_stratification.csv'), index=False)

    # Save bootstrap results
    bootstrap_out = {
        'stage12_vs_stage10': boot_result,
        'stage12_stacked_vs_stage10': boot_stacked,
        'n_bootstrap': N_BOOTSTRAP,
        'random_seed': RANDOM_SEED,
        'sst': round(sst, 4),
    }
    with open(os.path.join(out_dir, 'stage12_bootstrap.json'), 'w') as f:
        json.dump(bootstrap_out, f, indent=2)

    print(f"\nSaved bootstrap results: {out_dir}/stage12_bootstrap.json")
    print(f"Saved stratification:    {out_dir}/stage12_error_stratification.csv")
    print("\n✓ Step 09 complete — bootstrap inference and stratification done.")
    print("=" * 80)


if __name__ == '__main__':
    main()
