"""
35_contact_edge_model.py
Target A / Sections 4, 6, 13, 19: Contact-Edge Graph Transition Prediction
Models:
- B1: Marginal Frequency Baseline
- B2: Balanced Logistic Regression Baseline
- B4: Non-Linear Edge Classifier (Random Forest / Gradient Boosting with class weighting)
Tasks:
- Edge Loss Prediction: P(e in E_WT -> LOST in E_MUT)
- Edge Gain Prediction: P(e notin E_WT -> GAINED in E_MUT)
- Multi-Class Edge Transition: RETAINED vs LOST vs GAINED
Outputs:
- results/structural/stage4_contact_edge_metrics.csv
- artifacts/structural/stage4_best_model/contact_edge_model.joblib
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
    average_precision_score, brier_score_loss
)
import joblib

def evaluate_binary_edge(y_true, y_prob, threshold=0.5):
    mask = ~np.isnan(y_true) & ~np.isnan(y_prob)
    yt = y_true[mask].astype(int)
    yp = y_prob[mask]
    if len(np.unique(yt)) < 2:
        return {'n': len(yt), 'precision': np.nan, 'recall': np.nan, 'f1': np.nan, 'auroc': np.nan, 'auprc': np.nan, 'brier': np.nan}
    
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
    brier = float(brier_score_loss(yt, yp))

    return {
        'n': len(yt),
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auroc': auroc,
        'auprc': auprc,
        'brier': brier
    }

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 35: CONTACT-EDGE GRAPH-EDIT PREDICTION")
    print("=" * 70)

    dataset_path = Path("data/structural/contact_edges_dataset.parquet")
    if not dataset_path.exists():
        print(f"[ERROR] Edge dataset {dataset_path} not found.")
        sys.exit(1)

    df = pd.read_parquet(dataset_path)
    print(f"Loaded {len(df)} candidate contact edges.")

    feature_cols = [c for c in df.columns if c.startswith('INPUT_')]
    print(f"Using {len(feature_cols)} strictly WT & counterfactual mutation features.")

    # Partitions
    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    results = []
    saved_models = {}

    # -------------------------------------------------------------
    # TASK 1: Edge Loss Prediction among existing WT contacts (c_wt == 1)
    # -------------------------------------------------------------
    print("\n--- Task 1: Predicting Contact Edge Loss (P(e -> LOST)) ---")
    df_wt_contacts = df[df['INPUT_edge_wt_is_contact'] == 1].copy()
    print(f"Existing WT contact edges: {len(df_wt_contacts)} (Dev: {(df_wt_contacts['split_partition'] == 'development_experimental_dev').sum()}, Test: {(df_wt_contacts['split_partition'] == 'final_experimental_test').sum()})")

    tr_loss = df_wt_contacts[df_wt_contacts['split_partition'].str.startswith('train_')]
    dev_loss = df_wt_contacts[df_wt_contacts['split_partition'] == 'development_experimental_dev']
    test_loss = df_wt_contacts[df_wt_contacts['split_partition'] == 'final_experimental_test']

    X_tr = tr_loss[feature_cols].fillna(0).values
    y_tr = tr_loss['TARGET_edge_is_lost'].values

    X_dev = dev_loss[feature_cols].fillna(0).values
    y_dev = dev_loss['TARGET_edge_is_lost'].values

    X_test = test_loss[feature_cols].fillna(0).values
    y_test = test_loss['TARGET_edge_is_lost'].values

    scaler_loss = StandardScaler()
    X_tr_s = scaler_loss.fit_transform(X_tr)
    X_dev_s = scaler_loss.transform(X_dev)
    X_test_s = scaler_loss.transform(X_test)

    # B1: Frequency baseline
    loss_freq = float(y_tr.mean())
    p_dev_b1 = np.full(len(y_dev), loss_freq)
    p_test_b1 = np.full(len(y_test), loss_freq)
    m_dev_b1 = evaluate_binary_edge(y_dev, p_dev_b1)
    m_test_b1 = evaluate_binary_edge(y_test, p_test_b1)
    results.append({
        'task': 'edge_loss', 'model': 'B1_Frequency_Baseline',
        'dev_n': m_dev_b1['n'], 'dev_precision': m_dev_b1['precision'], 'dev_recall': m_dev_b1['recall'],
        'dev_f1': m_dev_b1['f1'], 'dev_auroc': m_dev_b1['auroc'], 'dev_auprc': m_dev_b1['auprc'], 'dev_brier': m_dev_b1['brier'],
        'test_n': m_test_b1['n'], 'test_precision': m_test_b1['precision'], 'test_recall': m_test_b1['recall'],
        'test_f1': m_test_b1['f1'], 'test_auroc': m_test_b1['auroc'], 'test_auprc': m_test_b1['auprc'], 'test_brier': m_test_b1['brier']
    })

    # B2: Logistic Regression (Balanced)
    clf_b2 = LogisticRegression(class_weight='balanced', random_state=42, max_iter=500)
    clf_b2.fit(X_tr_s, y_tr)
    p_dev_b2 = clf_b2.predict_proba(X_dev_s)[:, 1]
    p_test_b2 = clf_b2.predict_proba(X_test_s)[:, 1]
    m_dev_b2 = evaluate_binary_edge(y_dev, p_dev_b2)
    m_test_b2 = evaluate_binary_edge(y_test, p_test_b2)
    results.append({
        'task': 'edge_loss', 'model': 'B2_LogisticRegression_Balanced',
        'dev_n': m_dev_b2['n'], 'dev_precision': m_dev_b2['precision'], 'dev_recall': m_dev_b2['recall'],
        'dev_f1': m_dev_b2['f1'], 'dev_auroc': m_dev_b2['auroc'], 'dev_auprc': m_dev_b2['auprc'], 'dev_brier': m_dev_b2['brier'],
        'test_n': m_test_b2['n'], 'test_precision': m_test_b2['precision'], 'test_recall': m_test_b2['recall'],
        'test_f1': m_test_b2['f1'], 'test_auroc': m_test_b2['auroc'], 'test_auprc': m_test_b2['auprc'], 'test_brier': m_test_b2['brier']
    })

    # B4: Random Forest Edge Classifier
    clf_b4 = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)
    clf_b4.fit(X_tr_s, y_tr)
    p_dev_b4 = clf_b4.predict_proba(X_dev_s)[:, 1]
    p_test_b4 = clf_b4.predict_proba(X_test_s)[:, 1]
    m_dev_b4 = evaluate_binary_edge(y_dev, p_dev_b4)
    m_test_b4 = evaluate_binary_edge(y_test, p_test_b4)
    saved_models['edge_loss_model'] = clf_b4
    results.append({
        'task': 'edge_loss', 'model': 'B4_RandomForest_Edge_Classifier',
        'dev_n': m_dev_b4['n'], 'dev_precision': m_dev_b4['precision'], 'dev_recall': m_dev_b4['recall'],
        'dev_f1': m_dev_b4['f1'], 'dev_auroc': m_dev_b4['auroc'], 'dev_auprc': m_dev_b4['auprc'], 'dev_brier': m_dev_b4['brier'],
        'test_n': m_test_b4['n'], 'test_precision': m_test_b4['precision'], 'test_recall': m_test_b4['recall'],
        'test_f1': m_test_b4['f1'], 'test_auroc': m_test_b4['auroc'], 'test_auprc': m_test_b4['auprc'], 'test_brier': m_test_b4['brier']
    })

    print(f"Edge Loss Prediction (B4 RF): Dev AUROC = {m_dev_b4['auroc']:.4f}, AUPRC = {m_dev_b4['auprc']:.4f}, Test AUROC = {m_test_b4['auroc']:.4f}")

    # -------------------------------------------------------------
    # TASK 2: Edge Gain Prediction among non-contact proximity pairs (c_wt == 0)
    # -------------------------------------------------------------
    print("\n--- Task 2: Predicting Contact Edge Gain (P(e -> GAINED)) ---")
    df_prox = df[df['INPUT_edge_wt_is_contact'] == 0].copy()
    print(f"Proximity non-contact candidate edges: {len(df_prox)} (Dev: {(df_prox['split_partition'] == 'development_experimental_dev').sum()}, Test: {(df_prox['split_partition'] == 'final_experimental_test').sum()})")

    tr_gain = df_prox[df_prox['split_partition'].str.startswith('train_')]
    dev_gain = df_prox[df_prox['split_partition'] == 'development_experimental_dev']
    test_gain = df_prox[df_prox['split_partition'] == 'final_experimental_test']

    X_tr_g = tr_gain[feature_cols].fillna(0).values
    y_tr_g = tr_gain['TARGET_edge_is_gained'].values

    X_dev_g = dev_gain[feature_cols].fillna(0).values
    y_dev_g = dev_gain['TARGET_edge_is_gained'].values

    X_test_g = test_gain[feature_cols].fillna(0).values
    y_test_g = test_gain['TARGET_edge_is_gained'].values

    scaler_gain = StandardScaler()
    X_tr_gs = scaler_gain.fit_transform(X_tr_g)
    X_dev_gs = scaler_gain.transform(X_dev_g)
    X_test_gs = scaler_gain.transform(X_test_g)

    # B4: Random Forest Edge Gain Classifier
    clf_gain_b4 = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)
    clf_gain_b4.fit(X_tr_gs, y_tr_g)
    p_dev_gb4 = clf_gain_b4.predict_proba(X_dev_gs)[:, 1]
    p_test_gb4 = clf_gain_b4.predict_proba(X_test_gs)[:, 1]
    m_dev_gb4 = evaluate_binary_edge(y_dev_g, p_dev_gb4)
    m_test_gb4 = evaluate_binary_edge(y_test_g, p_test_gb4)
    saved_models['edge_gain_model'] = clf_gain_b4

    results.append({
        'task': 'edge_gain', 'model': 'B4_RandomForest_Edge_Classifier',
        'dev_n': m_dev_gb4['n'], 'dev_precision': m_dev_gb4['precision'], 'dev_recall': m_dev_gb4['recall'],
        'dev_f1': m_dev_gb4['f1'], 'dev_auroc': m_dev_gb4['auroc'], 'dev_auprc': m_dev_gb4['auprc'], 'dev_brier': m_dev_gb4['brier'],
        'test_n': m_test_gb4['n'], 'test_precision': m_test_gb4['precision'], 'test_recall': m_test_gb4['recall'],
        'test_f1': m_test_gb4['f1'], 'test_auroc': m_test_gb4['auroc'], 'test_auprc': m_test_gb4['auprc'], 'test_brier': m_test_gb4['brier']
    })

    print(f"Edge Gain Prediction (B4 RF): Dev AUROC = {m_dev_gb4['auroc']:.4f}, AUPRC = {m_dev_gb4['auprc']:.4f}, Test AUROC = {m_test_gb4['auroc']:.4f}")

    df_res = pd.DataFrame(results)
    out_csv = Path("results/structural/stage4_contact_edge_metrics.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved contact-edge metrics to {out_csv}")

    model_dir = Path("artifacts/structural/stage4_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'models': saved_models,
        'scaler_loss': scaler_loss,
        'scaler_gain': scaler_gain,
        'features': feature_cols
    }, model_dir / "contact_edge_model.joblib")
    print(f"[SAVED] Saved contact edge models to {model_dir / 'contact_edge_model.joblib'}")

    print("\nSummary of Edge Transition Prediction Performance:")
    print(df_res[['task', 'model', 'dev_f1', 'dev_auroc', 'dev_auprc', 'test_f1', 'test_auroc', 'test_auprc']].to_string(index=False))

if __name__ == "__main__":
    main()
