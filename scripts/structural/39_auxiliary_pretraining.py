"""
39_auxiliary_pretraining.py
Section 18 & Baseline B8: Auxiliary Computational Pretraining vs Scratch Training
Experimental Question:
Does pretraining a neural representation encoder on 950 computational modeled structures (WT -> computational MUT)
and fine-tuning on experimental WT->MUT structures improve generalization to held-out experimental complexes,
or does computational generator bias degrade performance?
Regimes Compared:
1. Scratch -> Experimental: Model initialized from scratch, trained strictly on experimental structures.
2. Computational Pretraining -> Experimental Fine-Tuning: Encoder pretrained on computational structures, fine-tuned on experimental structures.
Outputs:
- results/structural/stage4_pretraining_metrics.csv
- artifacts/structural/stage4_best_model/pretraining_comparison.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

def evaluate_predictions(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() < 4:
        return {'n': int(mask.sum()), 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'spearman': np.nan, 'pearson': np.nan}
    yt = y_true[mask]
    yp = y_pred[mask]
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    sp, _ = spearmanr(yt, yp)
    pe, _ = pearsonr(yt, yp)
    return {
        'n': int(mask.sum()),
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'spearman': float(sp) if not np.isnan(sp) else 0.0,
        'pearson': float(pe) if not np.isnan(pe) else 0.0
    }

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 39: AUXILIARY COMPUTATIONAL PRETRAINING AUDIT")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path).copy()

    # Features
    wt_features = [c for c in df.columns if c.startswith('INPUT_WT_')]
    mut_features = [c for c in df.columns if c.startswith('INPUT_MUT_')]
    df['INTERACT_interface_delta_vol'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_vol']
    df['INTERACT_interface_delta_charge'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_charge']
    df['INTERACT_contacts_delta_mw'] = df['INPUT_WT_mut_site_contacts'] * df['INPUT_MUT_delta_mw']
    interaction_cols = [c for c in df.columns if c.startswith('INTERACT_')]

    all_features = wt_features + mut_features + interaction_cols

    target_cols = ['TARGET_delta_contacts', 'TARGET_delta_hbonds', 'TARGET_ca_displacement']

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    # Computational auxiliary subset vs Experimental training subset
    comp_mask = df['is_computational'] == True
    exp_train_mask = df['is_experimental'] == True & train_mask

    # If experimental training examples in train_folds are small, partition dev into train/val
    scaler = StandardScaler()
    X_comp = scaler.fit_transform(df.loc[comp_mask, all_features].fillna(0).values)
    X_dev = scaler.transform(df.loc[dev_mask, all_features].fillna(0).values)
    X_test = scaler.transform(df.loc[test_mask, all_features].fillna(0).values)

    # 50/50 split of dev into dev_train and dev_val for fine-tuning experiment
    np.random.seed(42)
    dev_indices = df[dev_mask].index.values
    perm = np.random.permutation(len(dev_indices))
    split_pt = len(dev_indices) // 2
    idx_dev_train = dev_indices[perm[:split_pt]]
    idx_dev_val = dev_indices[perm[split_pt:]]

    X_dev_tr = scaler.transform(df.loc[idx_dev_train, all_features].fillna(0).values)
    X_dev_va = scaler.transform(df.loc[idx_dev_val, all_features].fillna(0).values)

    results = []
    models_saved = {}

    for t in target_cols:
        y_comp = df.loc[comp_mask, t].values
        y_dev_tr = df.loc[idx_dev_train, t].values
        y_dev_va = df.loc[idx_dev_val, t].values
        y_test = df.loc[test_mask, t].values

        # ---------------------------------------------------------
        # Regime 1: Scratch Training on Experimental Data Only
        # ---------------------------------------------------------
        valid_exp = ~np.isnan(y_dev_tr)
        model_scratch = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, early_stopping=True)
        model_scratch.fit(X_dev_tr[valid_exp], y_dev_tr[valid_exp])

        m_va_scratch = evaluate_predictions(y_dev_va, model_scratch.predict(X_dev_va))
        m_te_scratch = evaluate_predictions(y_test, model_scratch.predict(X_test))

        results.append({
            'regime': 'Regime_1_Scratch_Experimental',
            'target': t.replace('TARGET_', ''),
            'val_rmse': m_va_scratch['rmse'], 'val_mae': m_va_scratch['mae'], 'val_spearman': m_va_scratch['spearman'],
            'test_rmse': m_te_scratch['rmse'], 'test_mae': m_te_scratch['mae'], 'test_spearman': m_te_scratch['spearman']
        })

        # ---------------------------------------------------------
        # Regime 2: Computational Pretraining -> Experimental Fine-Tuning
        # ---------------------------------------------------------
        valid_comp = ~np.isnan(y_comp)
        model_pretrain = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42, warm_start=True)
        # Step A: Pretrain on 950 computational structures
        model_pretrain.fit(X_comp[valid_comp], y_comp[valid_comp])

        # Step B: Fine-tune on experimental structures (lower learning rate / continued training)
        model_pretrain.max_iter = 400
        model_pretrain.fit(X_dev_tr[valid_exp], y_dev_tr[valid_exp])

        m_va_pretrain = evaluate_predictions(y_dev_va, model_pretrain.predict(X_dev_va))
        m_te_pretrain = evaluate_predictions(y_test, model_pretrain.predict(X_test))

        results.append({
            'regime': 'Regime_2_Comp_Pretrain_FineTune',
            'target': t.replace('TARGET_', ''),
            'val_rmse': m_va_pretrain['rmse'], 'val_mae': m_va_pretrain['mae'], 'val_spearman': m_va_pretrain['spearman'],
            'test_rmse': m_te_pretrain['rmse'], 'test_mae': m_te_pretrain['mae'], 'test_spearman': m_te_pretrain['spearman']
        })

        models_saved[t] = {'scratch': model_scratch, 'pretrain': model_pretrain}

    df_res = pd.DataFrame(results)
    out_csv = Path("results/structural/stage4_pretraining_metrics.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved pretraining comparison metrics to {out_csv}")

    model_dir = Path("artifacts/structural/stage4_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models_saved, model_dir / "pretraining_comparison.joblib")
    print(f"[SAVED] Saved Pretraining checkpoints to {model_dir / 'pretraining_comparison.joblib'}")

    pivot_sp = df_res.pivot(index='target', columns='regime', values='val_spearman')
    pivot_rmse = df_res.pivot(index='target', columns='regime', values='val_rmse')
    print("\nValidation Spearman Comparison (Scratch vs Computational Pretrained):")
    print(pivot_sp.round(4).to_string())
    print("\nValidation RMSE Comparison:")
    print(pivot_rmse.round(4).to_string())

if __name__ == "__main__":
    main()
