"""
005_domain_generalization.py
Stage 24 Script 005: Adversarial Domain Generalization for Family-Invariant Structural Prediction

Section 6 Requirements:
- Build lightweight adversarial/domain-invariant representation:
  * Primary head: predict internal deformation (Smooth L1 loss)
  * Adversarial auxiliary head: predict protein family/domain via Gradient Reversal Layer (GRL)
  * Strengths to compare: lambda in [0.0, 0.01, 0.05, 0.10]
- Governance:
  * Family classifier is an auxiliary training signal only
  * Zero family identity used at inference
  * Evaluated strictly on 5-Fold Family-Grouped holdout
- Output: results/stage24/STAGE24_DOMAIN_GENERALIZATION.csv
"""

import sys
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class DomainInvariantNet(nn.Module):
    def __init__(self, input_dim=60, hidden_dim=64, num_families=8):
        super().__init__()
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        # Primary regression head (internal deformation)
        self.primary_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )
        # Adversarial family classification head
        self.domain_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_families)
        )

    def forward(self, x, alpha=0.0):
        feat = self.feature_extractor(x)
        pred_deform = self.primary_head(feat).squeeze(-1)
        rev_feat = GradientReversalFunction.apply(feat, alpha)
        domain_logits = self.domain_head(rev_feat)
        return pred_deform, domain_logits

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

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 005: ADVERSARIAL DOMAIN GENERALIZATION EXPERIMENT")
    print("=" * 80)

    dataset_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(dataset_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    # Feature space: base predictions + uncertainty + disagreement + regime descriptors
    prefix = 'fam'
    pred_cols = [f'{prefix}_pred_v0', f'{prefix}_pred_g4', f'{prefix}_pred_h5', f'{prefix}_pred_r3']
    sig_cols = [f'{prefix}_sigma_v0', f'{prefix}_sigma_g4', f'{prefix}_sigma_h5']
    disagree_cols = [f'{prefix}_disagree_std', f'{prefix}_disagree_range', f'{prefix}_diff_v0_g4', f'{prefix}_diff_v0_h5', f'{prefix}_diff_g4_h5']
    regime_cols = [c for c in df.columns if c.startswith('regime_')]
    feature_cols = pred_cols + sig_cols + disagree_cols + regime_cols

    X_all = df[feature_cols].values
    input_dim = X_all.shape[1]

    # Map protein families to integer class labels
    families = df['protein_family'].astype(str).values
    unique_fams = sorted(list(set(families)))
    fam2idx = {f: i for i, f in enumerate(unique_fams)}
    fam_labels = np.array([fam2idx[f] for f in families])
    num_fams = len(unique_fams)

    lambdas = [0.0, 0.01, 0.05, 0.10]
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df, groups=df['protein_family']))

    results = []

    for lam in lambdas:
        print(f"\n--- Training Domain Invariant Net with lambda = {lam} (5-Fold Family CV) ---")
        oof_preds = np.zeros(N)

        for fold, (tr, te) in enumerate(splits):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_all[tr])
            X_te = scaler.transform(X_all[te])

            y_tr_t = torch.tensor(y_true[tr], dtype=torch.float32)
            y_te_t = torch.tensor(y_true[te], dtype=torch.float32)
            d_tr_t = torch.tensor(fam_labels[tr], dtype=torch.long)
            
            X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
            X_te_t = torch.tensor(X_te, dtype=torch.float32)

            torch.manual_seed(42 + fold)
            model = DomainInvariantNet(input_dim=input_dim, hidden_dim=64, num_families=num_fams)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

            # Train 40 epochs
            model.train()
            batch_size = 32
            n_batches = int(np.ceil(len(tr) / batch_size))

            for epoch in range(40):
                perm = torch.randperm(len(tr))
                for b in range(n_batches):
                    idx = perm[b*batch_size : (b+1)*batch_size]
                    bx, by, bd = X_tr_t[idx], y_tr_t[idx], d_tr_t[idx]

                    optimizer.zero_grad()
                    p_deform, p_domain = model(bx, alpha=lam)

                    l_reg = F.smooth_l1_loss(p_deform, by)
                    l_dom = F.cross_entropy(p_domain, bd)

                    loss = l_reg + (lam * l_dom if lam > 0 else 0.0)
                    loss.backward()
                    optimizer.step()

            model.eval()
            with torch.no_grad():
                pred_te, _ = model(X_te_t, alpha=0.0)
                oof_preds[te] = np.maximum(0.0, pred_te.cpu().numpy())

        mets = compute_metrics(y_true, oof_preds)
        print(f"  Lambda = {lam:4.2f} | R2 = {mets['R2']:+.4f} | MAE = {mets['MAE']:.4f} A | RMSE = {mets['RMSE']:.4f} | r = {mets['Pearson_r']:+.4f}")

        results.append({
            'experiment': 'Adversarial_Domain_Generalization',
            'lambda_adversarial': lam,
            'N': N,
            **mets,
            'Delta_R2_vs_V0': round(mets['R2'] - 0.2409, 4),
            'Delta_MAE_vs_V0': round(mets['MAE'] - 0.8561, 4)
        })

    df_res = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE24_DOMAIN_GENERALIZATION.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Domain generalization experiment saved to {out_csv}")

if __name__ == "__main__":
    main()
