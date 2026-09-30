"""
Stage 3 - Step 8: Simple Baselines, Source-Holdout Validation & Source Quality Ablation
Covers:
- Section 14: Simple baselines under PDB GroupKFold -> results/stage3/simple_baselines_groupkfold.csv
  1. ESM + Physics -> XGBoost
  2. ESM + Physics -> Ridge / ElasticNet
  3. ESM + Physics + Structure -> XGBoost
  4. ESM + Physics + Structure -> Small MLP
- Section 15: Leave-One-Source-Out Validation -> results/stage3/source_holdout_validation.csv
  Train on external source A, validate on held-out source B
- Section 16: Source Quality Ablation -> results/stage3/source_quality_ablation.csv
  NABE, PNBACE, DeepPNI, and pairwise combinations evaluated under PDB GroupKFold
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - sse / max(1e-6, sst)
    r, p_val = stats.pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-6 else (0.0, 1.0)
    rho, _ = stats.spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-6 else (0.0, 1.0)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return {
        'N': len(y_true),
        'Pearson_r': round(float(r), 4),
        'Spearman_rho': round(float(rho), 4),
        'R2': round(float(r2), 4),
        'MAE': round(float(mae), 4),
        'RMSE': round(float(rmse), 4),
        'p_val': p_val
    }

class SmallMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def evaluate_model_groupkfold(X, y, groups, model_type, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y))

    for tr_idx, val_idx in gkf.split(X, y, groups):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        if model_type == 'xgboost':
            model = xgb.XGBRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
            )
            model.fit(X_tr_s, y_tr)
            oof_preds[val_idx] = model.predict(X_val_s)

        elif model_type == 'ridge':
            model = Ridge(alpha=100.0, random_state=42)
            model.fit(X_tr_s, y_tr)
            oof_preds[val_idx] = model.predict(X_val_s)

        elif model_type == 'elasticnet':
            model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42, max_iter=2000)
            model.fit(X_tr_s, y_tr)
            oof_preds[val_idx] = model.predict(X_val_s)

        elif model_type == 'mlp':
            torch.manual_seed(42)
            mlp = SmallMLP(input_dim=X.shape[1], hidden_dim=64, dropout=0.2)
            opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
            crit = nn.HuberLoss(delta=1.0)

            t_x_tr = torch.tensor(X_tr_s, dtype=torch.float32)
            t_y_tr = torch.tensor(y_tr, dtype=torch.float32)
            t_x_val = torch.tensor(X_val_s, dtype=torch.float32)

            ds = TensorDataset(t_x_tr, t_y_tr)
            dl = DataLoader(ds, batch_size=32, shuffle=True)

            mlp.train()
            for _ in range(40):
                for bx, by in dl:
                    opt.zero_grad()
                    p = mlp(bx)
                    loss = crit(p, by)
                    loss.backward()
                    opt.step()

            mlp.eval()
            with torch.no_grad():
                oof_preds[val_idx] = mlp(t_x_val).numpy()

    return compute_metrics(y, oof_preds)

def main():
    print("================================================================================")
    print("STAGE 3 - STEP 8: SIMPLE BASELINES, SOURCE-HOLDOUT & ABLATION AUDIT")
    print("================================================================================")

    out_dir = "results/stage3"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load Data
    tr_data = np.load("data/stage2_features/stage2_master_train_features.npz")
    df_meta = pd.read_csv("data/expanded/expanded_train_pool.csv")

    X_esm = tr_data['esm_feats']               # 1280d
    X_wt = tr_data['wt_graph_feats']           # 64d
    X_delta = tr_data['multiscale_graph_feats'] # 448d
    X_phys = tr_data['phys_feats']             # 38d
    y_all = tr_data['y']
    pdb_groups = tr_data['pdb_ids']

    X_esm_phys = np.hstack([X_esm, X_phys])
    X_all = np.hstack([X_esm, X_wt, X_delta, X_phys])

    # --------------------------------------------------------------------------
    # 2. Section 14: Simple Transfer Baselines under PDB GroupKFold
    # --------------------------------------------------------------------------
    print("\n--- Section 14: Evaluating Simple Transfer Baselines (5-Fold PDB GroupKFold) ---")
    baselines = [
        ("Baseline 1: ESM + Physics -> XGBoost", X_esm_phys, 'xgboost'),
        ("Baseline 2a: ESM + Physics -> Ridge", X_esm_phys, 'ridge'),
        ("Baseline 2b: ESM + Physics -> ElasticNet", X_esm_phys, 'elasticnet'),
        ("Baseline 3: ESM + Physics + Structure -> XGBoost", X_all, 'xgboost'),
        ("Baseline 4: ESM + Physics + Structure -> Small MLP", X_all, 'mlp')
    ]

    baseline_rows = []
    for name, X_mat, mtype in baselines:
        print(f"  Running: {name}...")
        m = evaluate_model_groupkfold(X_mat, y_all, pdb_groups, model_type=mtype, n_splits=5)
        print(f"    Pearson r = {m['Pearson_r']:.4f} | R2 = {m['R2']:.4f} | MAE = {m['MAE']:.4f}")
        baseline_rows.append({
            "Model": name,
            "Representation": "ESM + Physics" if "ESM + Physics ->" in name else "ESM + Physics + Structure",
            "Model_Type": mtype.upper(),
            "Protocol": "5-Fold PDB GroupKFold",
            "N": m['N'],
            "Pearson_r": m['Pearson_r'],
            "Spearman_rho": m['Spearman_rho'],
            "R2": m['R2'],
            "MAE": m['MAE'],
            "RMSE": m['RMSE'],
            "p_val": m['p_val']
        })

    df_base = pd.DataFrame(baseline_rows)
    base_csv = os.path.join(out_dir, "simple_baselines_groupkfold.csv")
    df_base.to_csv(base_csv, index=False)
    print(f"[SAVED] Simple baselines saved to: {base_csv}")

    # --------------------------------------------------------------------------
    # 3. Section 15: Critical Source-Holdout Experiment (Leave-One-Source-Out)
    # --------------------------------------------------------------------------
    print("\n--- Section 15: Leave-One-Source-Out Cross-Validation ---")
    # Primary sources in pool: NABE (875), PNBACE (305)
    # Let's group sources into 'NABE' and 'PNBACE'
    df_meta['major_source'] = df_meta['source'].apply(lambda s: 'PNBACE' if 'PNBACE' in s else 'NABE')
    major_sources = ['NABE', 'PNBACE']

    holdout_rows = []
    for held_out in major_sources:
        tr_mask = (df_meta['major_source'] != held_out).values
        val_mask = (df_meta['major_source'] == held_out).values

        train_src = [s for s in major_sources if s != held_out]
        print(f"\n  Holding out source: {held_out} (N={val_mask.sum()}) | Training on: {train_src} (N={tr_mask.sum()})...")

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_all[tr_mask])
        y_tr = y_all[tr_mask]

        X_val = scaler.transform(X_all[val_mask])
        y_val = y_all[val_mask]

        # Evaluate XGBoost
        model_xgb = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
        model_xgb.fit(X_tr, y_tr)
        p_xgb = model_xgb.predict(X_val)
        m_xgb = compute_metrics(y_val, p_xgb)

        # Evaluate Ridge
        model_rdg = Ridge(alpha=100.0, random_state=42)
        model_rdg.fit(X_tr, y_tr)
        p_rdg = model_rdg.predict(X_val)
        m_rdg = compute_metrics(y_val, p_rdg)

        print(f"    XGBoost -> Held-out {held_out}: Pearson r = {m_xgb['Pearson_r']:.4f} | R2 = {m_xgb['R2']:.4f} | MAE = {m_xgb['MAE']:.4f}")
        print(f"    Ridge   -> Held-out {held_out}: Pearson r = {m_rdg['Pearson_r']:.4f} | R2 = {m_rdg['R2']:.4f} | MAE = {m_rdg['MAE']:.4f}")

        holdout_rows.append({
            "Held_Out_Source": held_out,
            "Training_Sources": "; ".join(train_src),
            "N_Train": int(tr_mask.sum()),
            "N_Held_Out": int(val_mask.sum()),
            "Model": "XGBoost",
            "Pearson_r": m_xgb['Pearson_r'],
            "Spearman_rho": m_xgb['Spearman_rho'],
            "R2": m_xgb['R2'],
            "MAE": m_xgb['MAE'],
            "RMSE": m_xgb['RMSE'],
            "Transfer_Verdict": "Transfers" if m_xgb['Pearson_r'] > 0.20 else "Poor Transfer"
        })
        holdout_rows.append({
            "Held_Out_Source": held_out,
            "Training_Sources": "; ".join(train_src),
            "N_Train": int(tr_mask.sum()),
            "N_Held_Out": int(val_mask.sum()),
            "Model": "Ridge",
            "Pearson_r": m_rdg['Pearson_r'],
            "Spearman_rho": m_rdg['Spearman_rho'],
            "R2": m_rdg['R2'],
            "MAE": m_rdg['MAE'],
            "RMSE": m_rdg['RMSE'],
            "Transfer_Verdict": "Transfers" if m_rdg['Pearson_r'] > 0.20 else "Poor Transfer"
        })

    df_holdout = pd.DataFrame(holdout_rows)
    holdout_csv = os.path.join(out_dir, "source_holdout_validation.csv")
    df_holdout.to_csv(holdout_csv, index=False)
    print(f"\n[SAVED] Source holdout validation saved to: {holdout_csv}")

    # --------------------------------------------------------------------------
    # 4. Section 16: Training-Data Quality Ablation
    # --------------------------------------------------------------------------
    print("\n--- Section 16: Training-Data Quality Ablation (Source Combinations) ---")
    # Combinations to evaluate under PDB GroupKFold:
    # 1. NABE only (875)
    # 2. PNBACE/SAMPDI only (305)
    # 3. All sources (1180)
    ablation_sets = [
        ("NABE Only", (df_meta['major_source'] == 'NABE').values),
        ("PNBACE / SAMPDI Only", (df_meta['major_source'] == 'PNBACE').values),
        ("All Sources (NABE + PNBACE)", np.ones(len(y_all), dtype=bool))
    ]

    ablation_rows = []
    for name, mask in ablation_sets:
        n_mut = int(mask.sum())
        n_pdb = int(df_meta.loc[mask, 'pdb_id'].nunique())
        print(f"  Evaluating Ablation Population: {name} (N={n_mut}, PDBs={n_pdb})...")

        X_sub = X_esm_phys[mask]
        y_sub = y_all[mask]
        groups_sub = pdb_groups[mask]

        m_xgb = evaluate_model_groupkfold(X_sub, y_sub, groups_sub, model_type='xgboost', n_splits=5)
        m_rdg = evaluate_model_groupkfold(X_sub, y_sub, groups_sub, model_type='ridge', n_splits=5)

        print(f"    XGBoost -> Pearson r = {m_xgb['Pearson_r']:.4f} | R2 = {m_xgb['R2']:.4f} | MAE = {m_xgb['MAE']:.4f}")
        print(f"    Ridge   -> Pearson r = {m_rdg['Pearson_r']:.4f} | R2 = {m_rdg['R2']:.4f} | MAE = {m_rdg['MAE']:.4f}")

        ablation_rows.append({
            "Dataset_Population": name,
            "N_Mutations": n_mut,
            "N_PDB_Complexes": n_pdb,
            "Model": "XGBoost (ESM + Physics)",
            "Protocol": "5-Fold PDB GroupKFold",
            "Pearson_r": m_xgb['Pearson_r'],
            "Spearman_rho": m_xgb['Spearman_rho'],
            "R2": m_xgb['R2'],
            "MAE": m_xgb['MAE'],
            "RMSE": m_xgb['RMSE']
        })
        ablation_rows.append({
            "Dataset_Population": name,
            "N_Mutations": n_mut,
            "N_PDB_Complexes": n_pdb,
            "Model": "Ridge (ESM + Physics)",
            "Protocol": "5-Fold PDB GroupKFold",
            "Pearson_r": m_rdg['Pearson_r'],
            "Spearman_rho": m_rdg['Spearman_rho'],
            "R2": m_rdg['R2'],
            "MAE": m_rdg['MAE'],
            "RMSE": m_rdg['RMSE']
        })

    df_abl = pd.DataFrame(ablation_rows)
    abl_csv = os.path.join(out_dir, "source_quality_ablation.csv")
    df_abl.to_csv(abl_csv, index=False)
    print(f"\n[SAVED] Source quality ablation saved to: {abl_csv}")
    print(df_abl[['Dataset_Population', 'N_Mutations', 'Model', 'Pearson_r', 'R2', 'MAE']].to_string(index=False))

    print("\nStep 8 complete successfully.")

if __name__ == '__main__':
    main()
