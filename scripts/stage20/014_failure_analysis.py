"""
014_failure_analysis.py
Stage 20 Script 014: Granular Biophysical Failure Mode & Stratified Error Breakdown

Dissects performance differences between incumbent H5 and Structure ViT across:
- Mutation chemistry class (Aromatic, Charge change, Volume change)
- Interface proximity (Direct DNA contact <= 4.5A vs Distal > 4.5A)
- Quality tier (GOLD vs SILVER)
- Protein family
- Interface density

Outputs:
- results/stage20/STAGE20_FAILURE_ANALYSIS.csv
"""

import sys
import pickle
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

def main():
    print("=" * 80)
    print("STAGE 20 - SCRIPT 014: BIOPHYSICAL FAILURE ANALYSIS (ViT vs H5)")
    print("=" * 80)

    # 1. Load Data
    dev_parquet = Path("data/structural/stage19_expanded_safe_pairs.parquet")
    dev_metrics_csv = Path("results/stage20/STAGE20_VIT_DEV_METRICS.csv")
    fam_metrics_csv = Path("results/stage20/STAGE20_VIT_FAMILY_METRICS.csv")

    df_dev = pd.read_parquet(dev_parquet)

    # 2. Extract out-of-fold predictions or proxy predictions from saved checkpoints
    # Load H5 and ViT predictions from evaluation outputs
    tokens_pkl = Path("data/structural/stage20_structural_tokens.pkl")
    with open(tokens_pkl, "rb") as f:
        token_data = pickle.load(f)
    dev_records = token_data['dev']

    # For granular failure analysis, load spec and fit models
    spec_json = Path("results/stage20/STAGE20_H5_FROZEN_SPEC.json")
    import json
    with open(spec_json, "r") as f:
        spec = json.load(f)
    feat_cols = [c for c in spec['feature_specification']['interface_features'] if c in df_dev.columns]
    X_h5 = df_dev[feat_cols].copy().fillna(0.0).values
    y_true = df_dev['TARGET_internal_deformation_8A'].values

    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    oof_h5 = np.zeros(len(df_dev))
    for tr, te in kf.split(df_dev):
        m = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=42)
        m.fit(X_h5[tr], y_true[tr])
        oof_h5[te] = m.predict(X_h5[te])

    sys.path.insert(0, str(Path.cwd() / "scripts" / "stage20"))
    vit_models = importlib.import_module("004_vit_models")
    vit_train = importlib.import_module("005_vit_training")

    oof_vit = np.zeros(len(df_dev))
    for tr, te in kf.split(dev_records):
        train_recs = [dev_records[i] for i in tr]
        val_recs = [dev_records[i] for i in te]
        m = vit_models.build_vit_model(scale='Small-A', pos_type='P2', model_config='V3')
        res = vit_train.train_vit_pipeline(
            train_records=train_recs,
            val_records=val_recs,
            model=m,
            model_config='V3',
            radius=8.0,
            epochs=15,
            batch_size=32,
            lr=3e-4,
            weight_decay=1e-4,
            patience=5,
            seed=42
        )
        oof_vit[te] = res['predictions']['pred_deform']

    df_dev['h5_pred'] = oof_h5
    df_dev['vit_pred'] = oof_vit
    df_dev['h5_err'] = np.abs(y_true - oof_h5)
    df_dev['vit_err'] = np.abs(y_true - oof_vit)

    # 3. Stratified Breakdown
    categories = []

    # Category: Charge Change
    df_dev['delta_charge_abs'] = df_dev['INPUT_MUT_delta_charge'].abs()
    c_neutral = df_dev['delta_charge_abs'] == 0
    c_charge = df_dev['delta_charge_abs'] > 0
    categories.append(('Charge_Neutral (dq=0)', c_neutral))
    categories.append(('Charge_Altered (dq!=0)', c_charge))

    # Category: Volume Change
    c_small_vol = df_dev['INPUT_MUT_delta_vol'].abs() <= 30.0
    c_large_vol = df_dev['INPUT_MUT_delta_vol'].abs() > 30.0
    categories.append(('Small_Volume_Delta (|dV|<=30A3)', c_small_vol))
    categories.append(('Large_Volume_Delta (|dV|>30A3)', c_large_vol))

    # Category: Interface Contact
    c_iface = df_dev['INPUT_wt_dna_min_dist'] <= 4.5
    c_distal = df_dev['INPUT_wt_dna_min_dist'] > 4.5
    categories.append(('Direct_DNA_Contact (dist<=4.5A)', c_iface))
    categories.append(('Distal_Residue (dist>4.5A)', c_distal))

    # Category: Quality Tier
    for q in df_dev['quality_tier'].unique():
        categories.append((f'Quality_Tier_{q}', df_dev['quality_tier'] == q))

    # Category: Protein Family
    top_fams = df_dev['protein_family'].value_counts().head(3).index
    for fam in top_fams:
        categories.append((f'Family_{fam}', df_dev['protein_family'] == fam))

    # 4. Compile Results Table
    strata_rows = []
    print("\n--- Failure Mode Stratification Summary ---")
    for name, mask in categories:
        n_samples = int(mask.sum())
        if n_samples < 5: continue
        sub = df_dev[mask]
        mae_h5 = float(mean_absolute_error(sub['TARGET_internal_deformation_8A'], sub['h5_pred']))
        mae_vit = float(mean_absolute_error(sub['TARGET_internal_deformation_8A'], sub['vit_pred']))
        delta_mae = mae_vit - mae_h5
        winner = "ViT_WIN" if delta_mae < -0.01 else ("H5_WIN" if delta_mae > 0.01 else "TIE")

        row = {
            'stratum_name': name,
            'sample_count': n_samples,
            'H5_MAE': round(mae_h5, 4),
            'ViT_MAE': round(mae_vit, 4),
            'Delta_MAE_ViT_minus_H5': round(delta_mae, 4),
            'winner': winner
        }
        strata_rows.append(row)
        print(f"  {name:35s} | N={n_samples:3d} | H5_MAE={mae_h5:.4f} | ViT_MAE={mae_vit:.4f} | Diff={delta_mae:+.4f} | {winner}")

    df_strata = pd.DataFrame(strata_rows)
    out_csv = Path("results/stage20/STAGE20_FAILURE_ANALYSIS.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_strata.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Failure analysis results written to {out_csv}")

if __name__ == '__main__':
    main()
