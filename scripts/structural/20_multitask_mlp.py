"""
20_multitask_mlp.py
Baseline Experiment E5: Multi-Task MLP (Specification Section 14 & 28)
Builds a multi-task neural network with a shared representation and task-specific heads
predicting all structural perturbation targets simultaneously.
Outputs:
- Appends E5 to results/structural/stage3_target_metrics.csv
- Saves model checkpoint to artifacts/structural/stage3_best_model/multitask_mlp.joblib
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
    print("STAGE 3 - SCRIPT 20: BASELINE E5 (MULTI-TASK MLP)")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    input_cols = [c for c in df.columns if c.startswith('INPUT_')]
    target_cols = [
        'TARGET_delta_contacts', 'TARGET_contacts_lost', 'TARGET_contacts_gained',
        'TARGET_delta_hbonds', 'TARGET_ca_displacement', 'TARGET_local_rmsd',
        'TARGET_delta_bsa', 'TARGET_structural_perturbation_index'
    ]

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    X_train_raw = df.loc[train_mask, input_cols].fillna(0).values
    X_dev_raw = df.loc[dev_mask, input_cols].fillna(0).values
    X_test_raw = df.loc[test_mask, input_cols].fillna(0).values

    # Scale inputs using ONLY training data
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train_raw)
    X_dev = scaler_X.transform(X_dev_raw)
    X_test = scaler_X.transform(X_test_raw)

    # Prepare multi-task targets (scale targets using training data only)
    Y_train_raw = df.loc[train_mask, target_cols].fillna(0).values
    scaler_Y = StandardScaler()
    Y_train = scaler_Y.fit_transform(Y_train_raw)

    print(f"Training Multi-Task MLP on {len(X_train)} samples, {len(input_cols)} input features, {len(target_cols)} structural targets...")

    # Multi-task architecture: Shared encoder (64 -> 32) predicting multi-output heads
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        alpha=0.01,
        learning_rate_init=0.005,
        max_iter=300,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15
    )

    mlp.fit(X_train, Y_train)
    print("Training complete.")

    # Predict and invert scaling
    P_dev_scaled = mlp.predict(X_dev)
    P_test_scaled = mlp.predict(X_test)

    P_dev = scaler_Y.inverse_transform(P_dev_scaled)
    P_test = scaler_Y.inverse_transform(P_test_scaled)

    # Save model checkpoint
    model_dir = Path("artifacts/structural/stage3_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': mlp, 'scaler_X': scaler_X, 'scaler_Y': scaler_Y, 'features': input_cols, 'targets': target_cols}, model_dir / "multitask_mlp.joblib")
    print(f"[SAVED] Saved Multi-Task MLP checkpoint to {model_dir / 'multitask_mlp.joblib'}")

    # Evaluate each target
    csv_path = Path("results/structural/stage3_target_metrics.csv")
    df_prev = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    results = df_prev.to_dict('records')

    for i, t in enumerate(target_cols):
        y_dev = df.loc[dev_mask, t].values
        y_test = df.loc[test_mask, t].values

        m_dev = evaluate_predictions(y_dev, P_dev[:, i])
        m_test = evaluate_predictions(y_test, P_test[:, i])

        results.append({
            'experiment': 'E5_multitask_mlp',
            'model': 'MultiTask_MLP',
            'target': t.replace('TARGET_', ''),
            'dev_n': m_dev['n'],
            'dev_rmse': m_dev['rmse'],
            'dev_mae': m_dev['mae'],
            'dev_r2': m_dev['r2'],
            'dev_spearman': m_dev['spearman'],
            'test_n': m_test['n'],
            'test_rmse': m_test['rmse'],
            'test_mae': m_test['mae'],
            'test_r2': m_test['r2'],
            'test_spearman': m_test['spearman']
        })

    df_out = pd.DataFrame(results)
    df_out.to_csv(csv_path, index=False)
    print(f"\n[SAVED] Appended Multi-Task MLP metrics to {csv_path}")

    # Print summary
    sub = df_out[(df_out['experiment'] == 'E5_multitask_mlp')][['target', 'dev_rmse', 'dev_mae', 'dev_spearman', 'test_rmse', 'test_spearman']]
    print("\nMulti-Task MLP Target Summary:")
    print(sub.to_string())

if __name__ == "__main__":
    main()
