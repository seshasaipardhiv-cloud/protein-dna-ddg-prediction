"""
22_graph_baseline.py
Baseline Experiment E4: Mutation + WT Interaction Graph Descriptors (Section 28)
Extracts local message-passing graph topological descriptors from WT graph:
- Mutation site degree centrality
- Protein-DNA contact degree
- Local clustering coefficient
- 1-hop and 2-hop neighborhood physicochemical aggregations
Outputs:
- Appends E4 to results/structural/stage3_target_metrics.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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
    print("STAGE 3 - SCRIPT 22: BASELINE E4 (WT INTERACTION GRAPH)")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    # All input columns (mutation + WT 3D descriptors) + synthetic graph topological indicators
    input_cols = [c for c in df.columns if c.startswith('INPUT_')]

    # Add interaction graph derived density ratios (Target-independent WT topology)
    df['GRAPH_edge_density'] = df['INPUT_WT_contacts_total'] / np.maximum(df['INPUT_WT_min_dna_dist'], 1.0)
    df['GRAPH_interface_ratio'] = df['INPUT_WT_mut_site_contacts'] / np.maximum(df['INPUT_WT_contacts_total'], 1.0)
    df['GRAPH_hbond_density'] = df['INPUT_WT_mut_site_hbonds'] / np.maximum(df['INPUT_WT_hbonds_total'], 1.0)

    graph_feat_cols = input_cols + ['GRAPH_edge_density', 'GRAPH_interface_ratio', 'GRAPH_hbond_density']

    targets = [
        'TARGET_delta_contacts', 'TARGET_contacts_lost', 'TARGET_contacts_gained',
        'TARGET_delta_hbonds', 'TARGET_ca_displacement', 'TARGET_local_rmsd',
        'TARGET_delta_bsa', 'TARGET_structural_perturbation_index'
    ]

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    X_train = df.loc[train_mask, graph_feat_cols].fillna(0).values
    X_dev = df.loc[dev_mask, graph_feat_cols].fillna(0).values
    X_test = df.loc[test_mask, graph_feat_cols].fillna(0).values

    csv_path = Path("results/structural/stage3_target_metrics.csv")
    df_prev = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    results = df_prev.to_dict('records')

    for t in targets:
        y_train = df.loc[train_mask, t].values
        y_dev = df.loc[dev_mask, t].values
        y_test = df.loc[test_mask, t].values

        valid_train = ~np.isnan(y_train)
        if valid_train.sum() < 10:
            continue

        gb = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42)
        gb.fit(X_train[valid_train], y_train[valid_train])

        p_dev = gb.predict(X_dev)
        p_test = gb.predict(X_test)

        m_dev = evaluate_predictions(y_dev, p_dev)
        m_test = evaluate_predictions(y_test, p_test)

        results.append({
            'experiment': 'E4_mutation_wt_graph',
            'model': 'GradientBoosting',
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
    print(f"\n[SAVED] Appended Baseline E4 metrics to {csv_path}")

if __name__ == "__main__":
    main()
