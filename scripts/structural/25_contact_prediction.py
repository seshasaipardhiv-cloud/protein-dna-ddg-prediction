"""
25_contact_prediction.py
Target A: Contact Graph Prediction & Remodeling Classifier (Specification Sections 4, 16, 28, 29)
Features:
- Mutation-Site Contact Remodeling:
  * Binary Mutation-Site Contact Loss (TARGET_mut_site_contacts_lost > 0)
  * Binary Mutation-Site Contact Gain (TARGET_mut_site_contacts_gained > 0)
  * High Global Contact Loss (TARGET_contacts_lost > median)
- Multi-class Net Contact Direction (Loss, Neutral, Gain)
- Uses strictly WT contact geometry + counterfactual mutation chemistry
Metrics Evaluated:
- Precision, Recall, F1-Score, AUROC, AUPRC
Outputs:
- results/structural/stage3_contact_metrics.csv
- artifacts/structural/stage3_best_model/contact_classifier.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report
)
import joblib

def evaluate_binary_classifier(y_true, y_prob, threshold=0.5):
    mask = ~np.isnan(y_true) & ~np.isnan(y_prob)
    yt = y_true[mask].astype(int)
    yp = y_prob[mask]
    if len(np.unique(yt)) < 2:
        return {'n': len(yt), 'precision': np.nan, 'recall': np.nan, 'f1': np.nan, 'auroc': np.nan, 'auprc': np.nan}
    
    y_pred = (yp >= threshold).astype(int)
    prec = float(precision_score(yt, y_pred, zero_division=0))
    rec = float(recall_score(yt, y_pred, zero_division=0))
    f1 = float(f1_score(yt, y_pred, zero_division=0))
    try:
        auroc = float(roc_auc_score(yt, yp))
    except Exception:
        auroc = np.nan
    try:
        auprc = float(average_precision_score(yt, yp))
    except Exception:
        auprc = np.nan

    return {
        'n': len(yt),
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auroc': auroc,
        'auprc': auprc
    }

def main():
    print("=" * 70)
    print("STAGE 3 - SCRIPT 25: CONTACT GRAPH PREDICTION & CLASSIFICATION")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    # 1. Feature preparation (Strictly WT + Counterfactual Mutation Chemistry)
    input_cols = [c for c in df.columns if c.startswith('INPUT_')]
    
    # Interaction terms
    df['INTERACT_interface_delta_vol'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_vol']
    df['INTERACT_interface_delta_charge'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_charge']
    df['INTERACT_interface_delta_hydro'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_hydro']
    df['INTERACT_contacts_delta_mw'] = df['INPUT_WT_mut_site_contacts'] * df['INPUT_MUT_delta_mw']
    interaction_cols = [c for c in df.columns if c.startswith('INTERACT_')]

    all_features = input_cols + interaction_cols
    print(f"Total features for contact prediction: {len(all_features)}")

    # 2. Binary target definitions
    df['TARGET_mut_site_loss_bin'] = (df['TARGET_mut_site_contacts_lost'] > 0).astype(int)
    df['TARGET_mut_site_gain_bin'] = (df['TARGET_mut_site_contacts_gained'] > 0).astype(int)
    
    # High global contact loss (top quartile or above median of training set)
    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    med_loss = df.loc[train_mask, 'TARGET_contacts_lost'].median()
    df['TARGET_high_contact_loss'] = (df['TARGET_contacts_lost'] > med_loss).astype(int)

    # Net remodeling sign: 0 = Neutral (delta == 0), 1 = Loss (delta < 0), 2 = Gain (delta > 0)
    df['TARGET_net_contact_class'] = np.where(
        df['TARGET_delta_contacts'] < 0, 1,
        np.where(df['TARGET_delta_contacts'] > 0, 2, 0)
    )

    X_train_raw = df.loc[train_mask, all_features].fillna(0).values
    X_dev_raw = df.loc[dev_mask, all_features].fillna(0).values
    X_test_raw = df.loc[test_mask, all_features].fillna(0).values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_dev = scaler.transform(X_dev_raw)
    X_test = scaler.transform(X_test_raw)

    results = []
    models = {}

    tasks = [
        ('mut_site_contact_loss', 'TARGET_mut_site_loss_bin'),
        ('mut_site_contact_gain', 'TARGET_mut_site_gain_bin'),
        ('high_global_contact_loss', 'TARGET_high_contact_loss'),
    ]

    for task_name, col_name in tasks:
        print(f"\n--- Training Binary Classifier for {task_name} ---")
        y_train = df.loc[train_mask, col_name].values
        y_dev = df.loc[dev_mask, col_name].values
        y_test = df.loc[test_mask, col_name].values

        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        clf.fit(X_train, y_train)
        models[task_name] = clf

        p_dev = clf.predict_proba(X_dev)[:, 1]
        p_test = clf.predict_proba(X_test)[:, 1]

        m_dev = evaluate_binary_classifier(y_dev, p_dev)
        m_test = evaluate_binary_classifier(y_test, p_test)

        results.append({
            'task': task_name,
            'type': 'binary',
            'model': 'RandomForest',
            'dev_n': m_dev['n'],
            'dev_precision': m_dev['precision'],
            'dev_recall': m_dev['recall'],
            'dev_f1': m_dev['f1'],
            'dev_auroc': m_dev['auroc'],
            'dev_auprc': m_dev['auprc'],
            'test_n': m_test['n'],
            'test_precision': m_test['precision'],
            'test_recall': m_test['recall'],
            'test_f1': m_test['f1'],
            'test_auroc': m_test['auroc'],
            'test_auprc': m_test['auprc'],
        })

    # Multi-class Net Remodeling (Neutral, Loss, Gain)
    print("\n--- Training Multi-class Net Remodeling Classifier ---")
    y_multi_train = df.loc[train_mask, 'TARGET_net_contact_class'].values
    y_multi_dev = df.loc[dev_mask, 'TARGET_net_contact_class'].values
    y_multi_test = df.loc[test_mask, 'TARGET_net_contact_class'].values

    clf_multi = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
    clf_multi.fit(X_train, y_multi_train)
    models['clf_multi'] = clf_multi

    p_dev_multi = clf_multi.predict(X_dev)
    p_test_multi = clf_multi.predict(X_test)
    prob_dev_multi = clf_multi.predict_proba(X_dev)
    prob_test_multi = clf_multi.predict_proba(X_test)

    dev_f1_macro = float(f1_score(y_multi_dev, p_dev_multi, average='macro', zero_division=0))
    test_f1_macro = float(f1_score(y_multi_test, p_test_multi, average='macro', zero_division=0))

    try:
        dev_auroc_ovr = float(roc_auc_score(y_multi_dev, prob_dev_multi, multi_class='ovr'))
    except Exception:
        dev_auroc_ovr = np.nan
    try:
        test_auroc_ovr = float(roc_auc_score(y_multi_test, prob_test_multi, multi_class='ovr'))
    except Exception:
        test_auroc_ovr = np.nan

    results.append({
        'task': 'net_contact_remodeling_multiclass',
        'type': 'multiclass_3way',
        'model': 'GradientBoosting',
        'dev_n': len(y_multi_dev),
        'dev_precision': float(precision_score(y_multi_dev, p_dev_multi, average='macro', zero_division=0)),
        'dev_recall': float(recall_score(y_multi_dev, p_dev_multi, average='macro', zero_division=0)),
        'dev_f1': dev_f1_macro,
        'dev_auroc': dev_auroc_ovr,
        'dev_auprc': np.nan,
        'test_n': len(y_multi_test),
        'test_precision': float(precision_score(y_multi_test, p_test_multi, average='macro', zero_division=0)),
        'test_recall': float(recall_score(y_multi_test, p_test_multi, average='macro', zero_division=0)),
        'test_f1': test_f1_macro,
        'test_auroc': test_auroc_ovr,
        'test_auprc': np.nan,
    })

    df_res = pd.DataFrame(results)
    out_csv = Path("results/structural/stage3_contact_metrics.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Contact classification metrics saved to {out_csv}")

    model_dir = Path("artifacts/structural/stage3_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({'models': models, 'scaler': scaler, 'features': all_features}, model_dir / "contact_classifier.joblib")
    print(f"[SAVED] Contact models saved to {model_dir / 'contact_classifier.joblib'}")

    print("\nSummary of Contact Prediction Performance:")
    print(df_res[['task', 'model', 'dev_precision', 'dev_recall', 'dev_f1', 'dev_auroc', 'test_f1', 'test_auroc']].to_string())

if __name__ == "__main__":
    main()
