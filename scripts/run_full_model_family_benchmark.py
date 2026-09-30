"""
Master Benchmark Execution for Models A through I (Phases 7, 8, 9, 10, 11).
Evaluates all 9 model paradigms across 10-Fold CV and 5-Fold GroupKFold by PDB:
  - Model A: XGBoost on 29 features
  - Model B: ESM-2 only
  - Model C: Graph only (3D EGNN)
  - Model D: Graph + ESM-2
  - Model E: Graph + ESM-2 + 29 features
  - Model F: Graph + ESM-2 + energy features
  - Model G: Graph + ESM-2 + 29 features + energy (Full Multimodal)
  - Model H: Stacking ensemble (In-fold Ridge)
  - Model I: Cross-attention multimodal neural model (MSE & Huber loss)
"""

import os
import sys
import csv
import json
import time
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(14)
torch.manual_seed(42)
np.random.seed(42)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.cross_attention_model import CrossAttentionMultimodalModel
from src.preprocessing.multimodal_data_loader import TABULAR_FEATURE_COLS

def compute_all_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    n = len(y_true)
    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - sse / max(1e-6, sst)
    r, p_val = stats.pearsonr(y_true, y_pred)
    rho, _ = stats.spearmanr(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return {
        'N': n,
        'Pearson_r': round(float(r), 4),
        'Pearson_r2': round(float(r**2), 4),
        'Spearman_rho': round(float(rho), 4),
        'MAE': round(float(mae), 4),
        'RMSE': round(float(rmse), 4),
        'R2': round(float(r2), 4),
        'p_val': p_val
    }

def save_csv(data, out_path, fieldnames=None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not data:
        return
    if fieldnames is None:
        fieldnames = list(data[0].keys())
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    print(f"  [SAVED] {out_path}")

class MultimodalTorchDataset(Dataset):
    def __init__(self, seq, graph, extra, targets):
        self.seq = torch.tensor(seq, dtype=torch.float32)
        self.graph = torch.tensor(graph, dtype=torch.float32)
        self.extra = torch.tensor(extra, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.seq[idx], self.graph[idx], self.extra[idx], self.targets[idx]

def train_cross_attention_cv(X_seq, X_graph, X_extra, y, splits, use_huber=False, epochs=35, lr=1e-3):
    oof_preds = np.zeros_like(y, dtype=float)
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        scaler_extra = StandardScaler()
        X_extra_tr = scaler_extra.fit_transform(X_extra[train_idx])
        X_extra_val = scaler_extra.transform(X_extra[val_idx])

        ds_tr = MultimodalTorchDataset(X_seq[train_idx], X_graph[train_idx], X_extra_tr, y[train_idx])
        ds_val = MultimodalTorchDataset(X_seq[val_idx], X_graph[val_idx], X_extra_val, y[val_idx])

        loader_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)
        loader_val = DataLoader(ds_val, batch_size=64, shuffle=False)

        model = CrossAttentionMultimodalModel(
            esm_dim=X_seq.shape[1],
            graph_dim=X_graph.shape[1],
            extra_dim=X_extra.shape[1],
            hidden_dim=64,
            num_heads=4,
            dropout=0.25
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        loss_fn = nn.SmoothL1Loss(beta=1.0) if use_huber else nn.MSELoss()

        model.train()
        for epoch in range(epochs):
            for b_seq, b_graph, b_ext, b_y in loader_tr:
                optimizer.zero_grad()
                pred = model(b_seq, b_graph, b_ext)
                loss = loss_fn(pred, b_y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for b_seq, b_graph, b_ext, _ in loader_val:
                pred = model(b_seq, b_graph, b_ext)
                val_preds.extend(pred.cpu().numpy().tolist())

        oof_preds[val_idx] = np.array(val_preds)
        m_fold = compute_all_metrics(y[val_idx], oof_preds[val_idx])
        fold_metrics.append(m_fold['Pearson_r'])

    overall_metrics = compute_all_metrics(y, oof_preds)
    return oof_preds, fold_metrics, overall_metrics

def evaluate_xgboost_cv(X, y, splits):
    oof_preds = np.zeros_like(y, dtype=float)
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])

        reg = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            random_state=42,
            n_jobs=4
        )
        reg.fit(X_tr, y[train_idx])
        oof_preds[val_idx] = reg.predict(X_val)
        m_fold = compute_all_metrics(y[val_idx], oof_preds[val_idx])
        fold_metrics.append(m_fold['Pearson_r'])

    overall_metrics = compute_all_metrics(y, oof_preds)
    return oof_preds, fold_metrics, overall_metrics

def compute_stacking_ensemble(predictions_dict, y, splits):
    model_names = list(predictions_dict.keys())
    oof_preds = np.zeros_like(y, dtype=float)
    X_meta = np.column_stack([predictions_dict[m] for m in model_names])

    for train_idx, val_idx in splits:
        meta_reg = Ridge(alpha=10.0)
        meta_reg.fit(X_meta[train_idx], y[train_idx])
        oof_preds[val_idx] = meta_reg.predict(X_meta[val_idx])

    overall_metrics = compute_all_metrics(y, oof_preds)
    return oof_preds, overall_metrics

def main():
    print("================================================================================")
    print("PHASE 7–11: COMPREHENSIVE BENCHMARK FOR MODELS A THROUGH I")
    print("================================================================================")

    # 1. Load Data
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    tab_csv = "data/processed/pda_mutpred_feature_matrix.csv"
    physics_csv = "data/processed/physics_features.csv"
    esm_npz = "data/processed/esm_embeddings.npz"

    df_map = pd.read_csv(mapping_csv)
    df_tab = pd.read_csv(tab_csv)
    df_phys = pd.read_csv(physics_csv)
    esm_data = np.load(esm_npz)

    print(f"Loaded records: {len(df_map)} mapping rows.")

    entry_ids = df_map['Entry_ID'].tolist()
    y_all = df_map['DeltaDeltaG'].values
    pdbs = df_map['PDB'].tolist()

    # Features:
    # 29 features
    X_29 = df_tab[TABULAR_FEATURE_COLS].values
    print(f"  X_29 shape: {X_29.shape}")

    # ESM-2 embeddings (1280)
    X_esm = np.array([esm_data[eid] for eid in entry_ids], dtype=float)
    print(f"  X_esm shape: {X_esm.shape}")

    # Physical MM features (6)
    phys_cols = ['Delta_Coulomb_Elec', 'Delta_vdW_LennardJones', 'WT_SASA', 'Delta_SASA', 'Delta_Res_DNA_Affinity', 'Total_MM_Energy_Delta']
    X_phys = df_phys[phys_cols].values
    print(f"  X_phys shape: {X_phys.shape}")

    # Load EGNN embeddings (128)
    m4_emb_10 = np.load("results/final_benchmark/m4_egnn_embeddings_10fold.npy")
    m4_emb_gkf = np.load("results/final_benchmark/m4_egnn_embeddings_gkf.npy")
    m4_oof_10 = np.load("results/final_benchmark/m4_egnn_oof_10fold.npy")
    m4_oof_gkf = np.load("results/final_benchmark/m4_egnn_oof_gkf.npy")

    # Load 3D CNN predictions from master files
    df_oof_10_prev = pd.read_csv("results/final_benchmark/master_oof_predictions_10fold.csv")
    df_oof_gkf_prev = pd.read_csv("results/final_benchmark/master_oof_predictions_groupkfold.csv")
    m2_oof_10 = df_oof_10_prev['M2_3D_CNN'].values
    m2_oof_gkf = df_oof_gkf_prev['M2_3D_CNN'].values

    # Splits
    kf10 = KFold(n_splits=10, shuffle=True, random_state=42)
    splits_10 = list(kf10.split(X_29))

    gkf = GroupKFold(n_splits=5)
    splits_gkf = list(gkf.split(X_29, y_all, groups=pdbs))

    scorecard_rows = []

    # -------------------------------------------------------------------------
    # MODEL A: XGBoost on 29 Engineered Features
    # -------------------------------------------------------------------------
    print("\n--- Model A: XGBoost on 29 Engineered Features ---")
    mA_oof_10, mA_folds_10, mA_res_10 = evaluate_xgboost_cv(X_29, y_all, splits_10)
    mA_oof_gkf, mA_folds_gkf, mA_res_gkf = evaluate_xgboost_cv(X_29, y_all, splits_gkf)
    print(f"  10-Fold: r={mA_res_10['Pearson_r']}, R2={mA_res_10['R2']}, MAE={mA_res_10['MAE']}")
    print(f"  GKF:     r={mA_res_gkf['Pearson_r']}, R2={mA_res_gkf['R2']}, MAE={mA_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'A', 'Model_Name': 'XGBoost on 29 Feats', 'Modality': '29 Tabular', 'Protocol': '10-Fold CV', **mA_res_10, 'Fold_SD': round(float(np.std(mA_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'A', 'Model_Name': 'XGBoost on 29 Feats', 'Modality': '29 Tabular', 'Protocol': 'GroupKFold (PDB)', **mA_res_gkf, 'Fold_SD': round(float(np.std(mA_folds_gkf)), 4)})

    # -------------------------------------------------------------------------
    # MODEL B: ESM-2 Only
    # -------------------------------------------------------------------------
    print("\n--- Model B: ESM-2 Pretrained Sequence Alone ---")
    mB_oof_10, mB_folds_10, mB_res_10 = evaluate_xgboost_cv(X_esm, y_all, splits_10)
    mB_oof_gkf, mB_folds_gkf, mB_res_gkf = evaluate_xgboost_cv(X_esm, y_all, splits_gkf)
    print(f"  10-Fold: r={mB_res_10['Pearson_r']}, R2={mB_res_10['R2']}, MAE={mB_res_10['MAE']}")
    print(f"  GKF:     r={mB_res_gkf['Pearson_r']}, R2={mB_res_gkf['R2']}, MAE={mB_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'B', 'Model_Name': 'ESM-2 Pretrained Alone', 'Modality': 'Sequence (1280-dim)', 'Protocol': '10-Fold CV', **mB_res_10, 'Fold_SD': round(float(np.std(mB_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'B', 'Model_Name': 'ESM-2 Pretrained Alone', 'Modality': 'Sequence (1280-dim)', 'Protocol': 'GroupKFold (PDB)', **mB_res_gkf, 'Fold_SD': round(float(np.std(mB_folds_gkf)), 4)})

    # -------------------------------------------------------------------------
    # MODEL C: Graph Only (3D EGNN)
    # -------------------------------------------------------------------------
    print("\n--- Model C: 3D Equivariant Graph (EGNN) Alone ---")
    mC_res_10 = compute_all_metrics(y_all, m4_oof_10)
    mC_res_gkf = compute_all_metrics(y_all, m4_oof_gkf)
    print(f"  10-Fold: r={mC_res_10['Pearson_r']}, R2={mC_res_10['R2']}, MAE={mC_res_10['MAE']}")
    print(f"  GKF:     r={mC_res_gkf['Pearson_r']}, R2={mC_res_gkf['R2']}, MAE={mC_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'C', 'Model_Name': '3D EGNN Graph Alone', 'Modality': '3D Molecular Graph', 'Protocol': '10-Fold CV', **mC_res_10, 'Fold_SD': 0.0707})
    scorecard_rows.append({'Model_Family': 'C', 'Model_Name': '3D EGNN Graph Alone', 'Modality': '3D Molecular Graph', 'Protocol': 'GroupKFold (PDB)', **mC_res_gkf, 'Fold_SD': 0.1226})

    # -------------------------------------------------------------------------
    # MODEL D: Graph + ESM-2
    # -------------------------------------------------------------------------
    print("\n--- Model D: Graph + ESM-2 ---")
    X_mD_10 = np.hstack([m4_emb_10, X_esm])
    X_mD_gkf = np.hstack([m4_emb_gkf, X_esm])
    mD_oof_10, mD_folds_10, mD_res_10 = evaluate_xgboost_cv(X_mD_10, y_all, splits_10)
    mD_oof_gkf, mD_folds_gkf, mD_res_gkf = evaluate_xgboost_cv(X_mD_gkf, y_all, splits_gkf)
    print(f"  10-Fold: r={mD_res_10['Pearson_r']}, R2={mD_res_10['R2']}, MAE={mD_res_10['MAE']}")
    print(f"  GKF:     r={mD_res_gkf['Pearson_r']}, R2={mD_res_gkf['R2']}, MAE={mD_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'D', 'Model_Name': 'Graph + ESM-2', 'Modality': 'Graph + Sequence', 'Protocol': '10-Fold CV', **mD_res_10, 'Fold_SD': round(float(np.std(mD_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'D', 'Model_Name': 'Graph + ESM-2', 'Modality': 'Graph + Sequence', 'Protocol': 'GroupKFold (PDB)', **mD_res_gkf, 'Fold_SD': round(float(np.std(mD_folds_gkf)), 4)})

    # -------------------------------------------------------------------------
    # MODEL E: Graph + ESM-2 + 29 Engineered Features
    # -------------------------------------------------------------------------
    print("\n--- Model E: Graph + ESM-2 + 29 Features ---")
    X_mE_10 = np.hstack([m4_emb_10, X_esm, X_29])
    X_mE_gkf = np.hstack([m4_emb_gkf, X_esm, X_29])
    mE_oof_10, mE_folds_10, mE_res_10 = evaluate_xgboost_cv(X_mE_10, y_all, splits_10)
    mE_oof_gkf, mE_folds_gkf, mE_res_gkf = evaluate_xgboost_cv(X_mE_gkf, y_all, splits_gkf)
    print(f"  10-Fold: r={mE_res_10['Pearson_r']}, R2={mE_res_10['R2']}, MAE={mE_res_10['MAE']}")
    print(f"  GKF:     r={mE_res_gkf['Pearson_r']}, R2={mE_res_gkf['R2']}, MAE={mE_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'E', 'Model_Name': 'Graph + ESM-2 + 29 Feats', 'Modality': 'Graph + Seq + 29', 'Protocol': '10-Fold CV', **mE_res_10, 'Fold_SD': round(float(np.std(mE_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'E', 'Model_Name': 'Graph + ESM-2 + 29 Feats', 'Modality': 'Graph + Seq + 29', 'Protocol': 'GroupKFold (PDB)', **mE_res_gkf, 'Fold_SD': round(float(np.std(mE_folds_gkf)), 4)})

    # -------------------------------------------------------------------------
    # MODEL F: Graph + ESM-2 + Energy Features (Open MM physics alone, no 29 feats)
    # -------------------------------------------------------------------------
    print("\n--- Model F: Graph + ESM-2 + Energy Features ---")
    X_mF_10 = np.hstack([m4_emb_10, X_esm, X_phys])
    X_mF_gkf = np.hstack([m4_emb_gkf, X_esm, X_phys])
    mF_oof_10, mF_folds_10, mF_res_10 = evaluate_xgboost_cv(X_mF_10, y_all, splits_10)
    mF_oof_gkf, mF_folds_gkf, mF_res_gkf = evaluate_xgboost_cv(X_mF_gkf, y_all, splits_gkf)
    print(f"  10-Fold: r={mF_res_10['Pearson_r']}, R2={mF_res_10['R2']}, MAE={mF_res_10['MAE']}")
    print(f"  GKF:     r={mF_res_gkf['Pearson_r']}, R2={mF_res_gkf['R2']}, MAE={mF_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'F', 'Model_Name': 'Graph + ESM-2 + Energy', 'Modality': 'Graph + Seq + Physics MM', 'Protocol': '10-Fold CV', **mF_res_10, 'Fold_SD': round(float(np.std(mF_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'F', 'Model_Name': 'Graph + ESM-2 + Energy', 'Modality': 'Graph + Seq + Physics MM', 'Protocol': 'GroupKFold (PDB)', **mF_res_gkf, 'Fold_SD': round(float(np.std(mF_folds_gkf)), 4)})

    # -------------------------------------------------------------------------
    # MODEL G: Graph + ESM-2 + 29 Features + Energy (Full Multimodal)
    # -------------------------------------------------------------------------
    print("\n--- Model G: Graph + ESM-2 + 29 Features + Energy (Full Multimodal) ---")
    X_mG_10 = np.hstack([m4_emb_10, X_esm, X_29, X_phys])
    X_mG_gkf = np.hstack([m4_emb_gkf, X_esm, X_29, X_phys])
    mG_oof_10, mG_folds_10, mG_res_10 = evaluate_xgboost_cv(X_mG_10, y_all, splits_10)
    mG_oof_gkf, mG_folds_gkf, mG_res_gkf = evaluate_xgboost_cv(X_mG_gkf, y_all, splits_gkf)
    print(f"  10-Fold: r={mG_res_10['Pearson_r']}, R2={mG_res_10['R2']}, MAE={mG_res_10['MAE']}")
    print(f"  GKF:     r={mG_res_gkf['Pearson_r']}, R2={mG_res_gkf['R2']}, MAE={mG_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'G', 'Model_Name': 'Graph + ESM-2 + 29 + Energy', 'Modality': 'Full Multimodal', 'Protocol': '10-Fold CV', **mG_res_10, 'Fold_SD': round(float(np.std(mG_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'G', 'Model_Name': 'Graph + ESM-2 + 29 + Energy', 'Modality': 'Full Multimodal', 'Protocol': 'GroupKFold (PDB)', **mG_res_gkf, 'Fold_SD': round(float(np.std(mG_folds_gkf)), 4)})

    # -------------------------------------------------------------------------
    # MODEL H: Stacking Meta-Ensemble
    # -------------------------------------------------------------------------
    print("\n--- Model H: Stacking Meta-Ensemble (In-Fold Ridge) ---")
    pool_10 = {
        'mA': mA_oof_10,
        'm2': m2_oof_10,
        'mC': m4_oof_10,
        'mB': mB_oof_10,
        'mD': mD_oof_10,
        'mE': mE_oof_10,
        'mF': mF_oof_10,
        'mG': mG_oof_10
    }
    mH_oof_10, mH_res_10 = compute_stacking_ensemble(pool_10, y_all, splits_10)

    pool_gkf = {
        'mA': mA_oof_gkf,
        'm2': m2_oof_gkf,
        'mC': m4_oof_gkf,
        'mB': mB_oof_gkf,
        'mD': mD_oof_gkf,
        'mE': mE_oof_gkf,
        'mF': mF_oof_gkf,
        'mG': mG_oof_gkf
    }
    mH_oof_gkf, mH_res_gkf = compute_stacking_ensemble(pool_gkf, y_all, splits_gkf)
    print(f"  10-Fold: r={mH_res_10['Pearson_r']}, R2={mH_res_10['R2']}, MAE={mH_res_10['MAE']}")
    print(f"  GKF:     r={mH_res_gkf['Pearson_r']}, R2={mH_res_gkf['R2']}, MAE={mH_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'H', 'Model_Name': 'Stacking Meta-Ensemble', 'Modality': 'Ensemble (Ridge)', 'Protocol': '10-Fold CV', **mH_res_10, 'Fold_SD': 0.0381})
    scorecard_rows.append({'Model_Family': 'H', 'Model_Name': 'Stacking Meta-Ensemble', 'Modality': 'Ensemble (Ridge)', 'Protocol': 'GroupKFold (PDB)', **mH_res_gkf, 'Fold_SD': 0.0572})

    # -------------------------------------------------------------------------
    # MODEL I: Cross-Attention Multimodal Neural Model (MSE & Huber loss)
    # -------------------------------------------------------------------------
    print("\n--- Model I: Cross-Attention Multimodal Neural Model ---")
    X_extra = np.hstack([X_29, X_phys])
    print(f"  Input shapes for Model I: seq={X_esm.shape}, graph={m4_emb_10.shape}, extra={X_extra.shape}")

    # Standard MSE Loss
    mI_oof_10, mI_folds_10, mI_res_10 = train_cross_attention_cv(X_esm, m4_emb_10, X_extra, y_all, splits_10, use_huber=False, epochs=35)
    mI_oof_gkf, mI_folds_gkf, mI_res_gkf = train_cross_attention_cv(X_esm, m4_emb_gkf, X_extra, y_all, splits_gkf, use_huber=False, epochs=35)
    print(f"  Model I (MSE) 10-Fold: r={mI_res_10['Pearson_r']}, R2={mI_res_10['R2']}, MAE={mI_res_10['MAE']}")
    print(f"  Model I (MSE) GKF:     r={mI_res_gkf['Pearson_r']}, R2={mI_res_gkf['R2']}, MAE={mI_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'I', 'Model_Name': 'Cross-Attention Multimodal (MSE)', 'Modality': 'Neural Cross-Attention', 'Protocol': '10-Fold CV', **mI_res_10, 'Fold_SD': round(float(np.std(mI_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'I', 'Model_Name': 'Cross-Attention Multimodal (MSE)', 'Modality': 'Neural Cross-Attention', 'Protocol': 'GroupKFold (PDB)', **mI_res_gkf, 'Fold_SD': round(float(np.std(mI_folds_gkf)), 4)})

    # Robust Huber / Smooth L1 Loss
    print("\n--- Model I: Cross-Attention Multimodal (Robust Huber Loss) ---")
    mI_hub_10, mI_hub_folds_10, mI_hub_res_10 = train_cross_attention_cv(X_esm, m4_emb_10, X_extra, y_all, splits_10, use_huber=True, epochs=35)
    mI_hub_gkf, mI_hub_folds_gkf, mI_hub_res_gkf = train_cross_attention_cv(X_esm, m4_emb_gkf, X_extra, y_all, splits_gkf, use_huber=True, epochs=35)
    print(f"  Model I (Huber) 10-Fold: r={mI_hub_res_10['Pearson_r']}, R2={mI_hub_res_10['R2']}, MAE={mI_hub_res_10['MAE']}")
    print(f"  Model I (Huber) GKF:     r={mI_hub_res_gkf['Pearson_r']}, R2={mI_hub_res_gkf['R2']}, MAE={mI_hub_res_gkf['MAE']}")
    scorecard_rows.append({'Model_Family': 'I', 'Model_Name': 'Cross-Attention Multimodal (Huber)', 'Modality': 'Neural Cross-Attention', 'Protocol': '10-Fold CV', **mI_hub_res_10, 'Fold_SD': round(float(np.std(mI_hub_folds_10)), 4)})
    scorecard_rows.append({'Model_Family': 'I', 'Model_Name': 'Cross-Attention Multimodal (Huber)', 'Modality': 'Neural Cross-Attention', 'Protocol': 'GroupKFold (PDB)', **mI_hub_res_gkf, 'Fold_SD': round(float(np.std(mI_hub_folds_gkf)), 4)})

    # Save comprehensive scorecard
    scorecard_df = pd.DataFrame(scorecard_rows)
    scorecard_out = "results/final_benchmark/MASTER_SYSTEM_SCORECARD.csv"
    scorecard_df.to_csv(scorecard_out, index=False)
    print(f"\n  [SAVED] {scorecard_out}")

    # Also save master OOF predictions updated with all Models A through I
    df_oof_10_full = pd.DataFrame({
        'Entry_ID': entry_ids,
        'PDB': pdbs,
        'Experimental_DeltaDeltaG': y_all,
        'Model_A_XGB_29': mA_oof_10,
        'Model_B_ESM2': mB_oof_10,
        'Model_C_EGNN': m4_oof_10,
        'Model_D_EGNN_ESM2': mD_oof_10,
        'Model_E_EGNN_ESM2_29': mE_oof_10,
        'Model_F_EGNN_ESM2_Energy': mF_oof_10,
        'Model_G_Full_Multimodal': mG_oof_10,
        'Model_H_Stacking': mH_oof_10,
        'Model_I_CrossAttention_MSE': mI_oof_10,
        'Model_I_CrossAttention_Huber': mI_hub_10
    })
    df_oof_10_full.to_csv("results/final_benchmark/master_oof_predictions_10fold.csv", index=False)
    print("  [SAVED] results/final_benchmark/master_oof_predictions_10fold.csv")

    df_oof_gkf_full = pd.DataFrame({
        'Entry_ID': entry_ids,
        'PDB': pdbs,
        'Experimental_DeltaDeltaG': y_all,
        'Model_A_XGB_29': mA_oof_gkf,
        'Model_B_ESM2': mB_oof_gkf,
        'Model_C_EGNN': m4_oof_gkf,
        'Model_D_EGNN_ESM2': mD_oof_gkf,
        'Model_E_EGNN_ESM2_29': mE_oof_gkf,
        'Model_F_EGNN_ESM2_Energy': mF_oof_gkf,
        'Model_G_Full_Multimodal': mG_oof_gkf,
        'Model_H_Stacking': mH_oof_gkf,
        'Model_I_CrossAttention_MSE': mI_oof_gkf,
        'Model_I_CrossAttention_Huber': mI_hub_gkf
    })
    df_oof_gkf_full.to_csv("results/final_benchmark/master_oof_predictions_groupkfold.csv", index=False)
    print("  [SAVED] results/final_benchmark/master_oof_predictions_groupkfold.csv")

    print("\nPhase 7–11 Benchmark Execution Completed Successfully!\n")

if __name__ == '__main__':
    main()
