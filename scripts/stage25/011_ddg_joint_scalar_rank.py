"""
011_ddg_joint_scalar_rank.py
Stage 25 Script 011: Two-Head Joint Scalar and Pairwise Ranking Affinity Optimization

Section 16 Requirements:
- Joint scalar-ranking objective:
  L = L_scalar + lambda * L_rank
- Head 1: Scalar ddG (Huber loss)
- Head 2: Pairwise ranking (Margin ranking loss for intra-complex pairs: (y_i - y_j) * (p_i - p_j) > margin)
- Test grid: lambda in [0.00, 0.05, 0.10, 0.20, 0.30, 0.50]
- Evaluated under 5-Fold WT-Complex CV (held-out complexes)
- Metrics:
  * Scalar: MAE, RMSE, R², Pearson r
  * Ranking: Pairwise concordance accuracy, Kendall tau, Spearman rho
- Output: results/stage25/STAGE25_DDG_JOINT_SCALAR_RANK.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]

STRUCT_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma']

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4)
    }

def compute_pairwise_accuracy(df_test, y_pred_col):
    total_pairs = 0
    correct_pairs = 0
    taus = []

    for _, grp in df_test.groupby('WT_PDB'):
        if len(grp) < 2:
            continue
        y = grp['measured_ddg'].values
        p = grp[y_pred_col].values
        n = len(y)
        for i in range(n):
            for j in range(i + 1, n):
                if y[i] != y[j]:
                    total_pairs += 1
                    if (p[i] - p[j]) * (y[i] - y[j]) > 0:
                        correct_pairs += 1
        if len(np.unique(y)) > 1 and len(np.unique(p)) > 1:
            kt, _ = kendalltau(y, p)
            if not np.isnan(kt):
                taus.append(kt)

    acc = float(correct_pairs / total_pairs) if total_pairs > 0 else 0.5
    mean_tau = float(np.mean(taus)) if len(taus) > 0 else 0.0
    return round(acc * 100.0, 2), round(mean_tau, 4)

class JointScalarRankNet(nn.Module):
    def __init__(self, in_features, hidden_dim=32):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, 16),
            nn.SiLU()
        )
        self.scalar_head = nn.Linear(16, 1)

    def forward(self, x):
        h = self.backbone(x)
        return self.scalar_head(h)

def create_intra_complex_pairs(df_fold):
    pair_i = []
    pair_j = []
    pair_sign = []

    for _, grp in df_fold.groupby('WT_PDB'):
        indices = grp.index.values
        y_vals = grp['measured_ddg'].values
        n = len(indices)
        for i in range(n):
            for j in range(i + 1, n):
                if y_vals[i] != y_vals[j]:
                    pair_i.append(indices[i])
                    pair_j.append(indices[j])
                    pair_sign.append(1.0 if y_vals[i] > y_vals[j] else -1.0)

    return np.array(pair_i), np.array(pair_j), np.array(pair_sign)

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 011: TWO-HEAD JOINT SCALAR & RANKING AFFINITY OPTIMIZATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p).reset_index(drop=True)
    N = len(df)
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    feature_cols = CHEM_COLS + STRUCT_COLS
    lambda_grid = [0.00, 0.05, 0.10, 0.20, 0.30, 0.50]

    results = []

    for lam in lambda_grid:
        oof_pred = np.zeros(N)
        gkf = GroupKFold(n_splits=5)

        for train_idx, test_idx in gkf.split(df, y_true, groups):
            df_train = df.iloc[train_idx].copy().reset_index(drop=True)
            df_test = df.iloc[test_idx].copy().reset_index(drop=True)

            X_tr = df_train[feature_cols].values
            y_tr = df_train['measured_ddg'].values
            X_te = df_test[feature_cols].values

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            torch.manual_seed(42)
            model = JointScalarRankNet(in_features=len(feature_cols), hidden_dim=32)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-3)
            huber_loss = nn.HuberLoss(delta=1.35)
            rank_loss = nn.MarginRankingLoss(margin=0.2)

            x_tr_tensor = torch.tensor(X_tr_s, dtype=torch.float32)
            y_tr_tensor = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)

            # Intra-complex pairs for ranking loss
            pi_idx, pj_idx, p_sign = create_intra_complex_pairs(df_train)
            has_pairs = len(pi_idx) > 0

            model.train()
            for epoch in range(60):
                optimizer.zero_grad()
                pred_tr = model(x_tr_tensor)
                l_scalar = huber_loss(pred_tr, y_tr_tensor)

                if has_pairs and lam > 0.0:
                    pred_i = pred_tr[pi_idx]
                    pred_j = pred_tr[pj_idx]
                    sign_tensor = torch.tensor(p_sign, dtype=torch.float32).unsqueeze(1)
                    l_rank = rank_loss(pred_i, pred_j, sign_tensor)
                    total_loss = l_scalar + lam * l_rank
                else:
                    total_loss = l_scalar

                total_loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                x_te_tensor = torch.tensor(X_te_s, dtype=torch.float32)
                pred_te = model(x_te_tensor).squeeze().numpy()
                oof_pred[test_idx] = pred_te

        df_eval = df.copy()
        df_eval['pred_ddg'] = oof_pred

        m = compute_metrics(y_true, oof_pred)
        acc, tau = compute_pairwise_accuracy(df_eval, 'pred_ddg')

        print(f"  lambda = {lam:.2f} | R²: {m['R2']:+.4f} | MAE: {m['MAE']:.4f} kcal/mol | Pearson: {m['Pearson_r']:+.4f} | Pairwise Acc: {acc:.2f}% (tau={tau:+.4f})")

        results.append({
            'lambda_rank': lam,
            'N': N,
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'R2': m['R2'],
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho'],
            'pairwise_accuracy_pct': acc,
            'intra_complex_kendall_tau': tau,
            'Delta_R2_vs_Unranked': round(m['R2'] - results[0]['R2'] if len(results) > 0 else 0.0, 4)
        })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_JOINT_SCALAR_RANK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved joint scalar-ranking results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
