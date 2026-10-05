"""
006_multitask_baseline.py
Stage 17 Minimal Multitask Architecture (M0 - M3)

Evaluates whether a shared representation across physical structural observables improves generalization:
Inputs: WT geometry + mutation identity (56 causal features)
Outputs (4 task heads):
1. Head 1 (continuous): Local internal deformation (8.0 A neighborhood)
2. Head 2 (probability): Interface contact-loss rate
3. Head 3 (probability): Interface contact-gain rate
4. Head 4 (continuous): Aligned C-alpha displacement (Kabsch)

Models evaluated:
- M0: Independent Specialist Models (B4 / B5 gradient boosting regressors / classifiers)
- M1: Shared Shallow Trunk (2-layer MLP) + 4 task heads with preregistered loss weighting:
      Config A: Equal normalized weights [1.0, 1.0, 1.0, 1.0]
      Config B: Geometry-heavy [2.0, 0.5, 0.5, 2.0]
      Config C: Edge-heavy [0.5, 2.0, 2.0, 0.5]
- M2: Shared Representation + Task-Specific Calibration (Platt scaling & residual scaling)
- M3: Shared Representation + Kendall-Gal Uncertainty Weighting

Evaluation:
- 5-fold WT-Complex Grouped CV
- Metrics for continuous heads: MAE, RMSE, Pearson r, Spearman rho
- Metrics for probability heads: AUROC, AUPRC, Brier score

Outputs:
- results/stage17/STAGE17_MULTITASK_METRICS.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
import warnings
warnings.filterwarnings('ignore')

def compute_continuous_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': mae, 'rmse': rmse, 'pearson_r': float(pr), 'spearman_rho': float(sr)}

def compute_prob_metrics(y_true, y_prob):
    mask = ~np.isnan(y_true) & ~np.isnan(y_prob)
    yt = y_true[mask]
    yp = y_prob[mask]
    # Binarize at median if continuous rate
    yt_bin = (yt >= np.median(yt)).astype(int)
    auroc = float(roc_auc_score(yt_bin, yp)) if len(np.unique(yt_bin)) > 1 and np.std(yp) > 1e-6 else 0.5
    auprc = float(average_precision_score(yt_bin, yp)) if len(np.unique(yt_bin)) > 1 else float(np.mean(yt_bin))
    brier = float(brier_score_loss(yt_bin, np.clip(yp, 0.0, 1.0)))
    return {'auroc': auroc, 'auprc': auprc, 'brier': brier}

class MultitaskNetwork:
    """NumPy-based 2-layer shared trunk MLP with 4 distinct task heads."""
    def __init__(self, in_dim=56, h1=32, h2=16, lr=0.005, epochs=150, weights=None, use_uncertainty=False, seed=42):
        self.rng = np.random.RandomState(seed)
        self.lr = lr
        self.epochs = epochs
        self.weights = weights if weights is not None else [1.0, 1.0, 1.0, 1.0]
        self.use_uncertainty = use_uncertainty
        
        # Xavier initialization
        self.W1 = self.rng.randn(in_dim, h1) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros(h1)
        self.W2 = self.rng.randn(h1, h2) * np.sqrt(2.0 / h1)
        self.b2 = np.zeros(h2)
        
        # 4 Heads
        self.W_h1 = self.rng.randn(h2, 1) * 0.1
        self.b_h1 = np.zeros(1)
        self.W_h2 = self.rng.randn(h2, 1) * 0.1
        self.b_h2 = np.zeros(1)
        self.W_h3 = self.rng.randn(h2, 1) * 0.1
        self.b_h3 = np.zeros(1)
        self.W_h4 = self.rng.randn(h2, 1) * 0.1
        self.b_h4 = np.zeros(1)
        
        # Log variance parameters for uncertainty weighting
        self.log_vars = np.zeros(4)
        
    def _relu(self, x): return np.maximum(0, x)
    def _sigmoid(self, x): return 1.0 / (1.0 + np.exp(-np.clip(x, -15, 15)))
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self._relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.h = self._relu(self.z2)
        
        # Head 1: continuous local deformation
        out1 = np.dot(self.h, self.W_h1) + self.b_h1
        # Head 2: loss probability
        out2 = self._sigmoid(np.dot(self.h, self.W_h2) + self.b_h2)
        # Head 3: gain probability
        out3 = self._sigmoid(np.dot(self.h, self.W_h3) + self.b_h3)
        # Head 4: continuous Ca displacement
        out4 = np.dot(self.h, self.W_h4) + self.b_h4
        
        return out1.ravel(), out2.ravel(), out3.ravel(), out4.ravel()
        
    def fit(self, X, y1, y2, y3, y4):
        N = len(X)
        for ep in range(self.epochs):
            # Forward
            p1, p2, p3, p4 = self.forward(X)
            
            # Gradients for Head 1 (Huber derivative)
            e1 = p1 - y1
            d_out1 = np.where(np.abs(e1) < 1.0, e1, np.sign(e1)).reshape(-1, 1) / N
            
            # Gradients for Head 2 (BCE derivative)
            d_out2 = (p2 - y2).reshape(-1, 1) / N
            
            # Gradients for Head 3 (BCE derivative)
            d_out3 = (p3 - y3).reshape(-1, 1) / N
            
            # Gradients for Head 4 (Huber derivative)
            e4 = p4 - y4
            d_out4 = np.where(np.abs(e4) < 1.0, e4, np.sign(e4)).reshape(-1, 1) / N
            
            # Apply task weighting
            if self.use_uncertainty:
                w1 = np.exp(-self.log_vars[0])
                w2 = np.exp(-self.log_vars[1])
                w3 = np.exp(-self.log_vars[2])
                w4 = np.exp(-self.log_vars[3])
                # Update log_vars
                loss1 = np.mean(np.where(np.abs(e1) < 1.0, 0.5 * e1**2, np.abs(e1) - 0.5))
                loss2 = -np.mean(y2 * np.log(np.clip(p2, 1e-7, 1)) + (1 - y2) * np.log(np.clip(1 - p2, 1e-7, 1)))
                loss3 = -np.mean(y3 * np.log(np.clip(p3, 1e-7, 1)) + (1 - y3) * np.log(np.clip(1 - p3, 1e-7, 1)))
                loss4 = np.mean(np.where(np.abs(e4) < 1.0, 0.5 * e4**2, np.abs(e4) - 0.5))
                
                self.log_vars[0] -= self.lr * 0.1 * (-np.exp(-self.log_vars[0]) * loss1 + 1.0)
                self.log_vars[1] -= self.lr * 0.1 * (-np.exp(-self.log_vars[1]) * loss2 + 1.0)
                self.log_vars[2] -= self.lr * 0.1 * (-np.exp(-self.log_vars[2]) * loss3 + 1.0)
                self.log_vars[3] -= self.lr * 0.1 * (-np.exp(-self.log_vars[3]) * loss4 + 1.0)
            else:
                w1, w2, w3, w4 = self.weights
                
            d_out1 *= w1
            d_out2 *= w2
            d_out3 *= w3
            d_out4 *= w4
            
            # Backprop to heads
            dW_h1 = np.dot(self.h.T, d_out1)
            db_h1 = np.sum(d_out1, axis=0)
            dW_h2 = np.dot(self.h.T, d_out2)
            db_h2 = np.sum(d_out2, axis=0)
            dW_h3 = np.dot(self.h.T, d_out3)
            db_h3 = np.sum(d_out3, axis=0)
            dW_h4 = np.dot(self.h.T, d_out4)
            db_h4 = np.sum(d_out4, axis=0)
            
            # Backprop into shared trunk
            dh = (np.dot(d_out1, self.W_h1.T) + np.dot(d_out2, self.W_h2.T) + 
                  np.dot(d_out3, self.W_h3.T) + np.dot(d_out4, self.W_h4.T))
            dz2 = dh * (self.z2 > 0)
            dW2 = np.dot(self.a1.T, dz2)
            db2 = np.sum(dz2, axis=0)
            
            da1 = np.dot(dz2, self.W2.T)
            dz1 = da1 * (self.z1 > 0)
            dW1 = np.dot(X.T, dz1)
            db1 = np.sum(dz1, axis=0)
            
            # Update parameters with weight decay
            decay = 1e-4
            self.W_h1 -= self.lr * (dW_h1 + decay * self.W_h1)
            self.b_h1 -= self.lr * db_h1
            self.W_h2 -= self.lr * (dW_h2 + decay * self.W_h2)
            self.b_h2 -= self.lr * db_h2
            self.W_h3 -= self.lr * (dW_h3 + decay * self.W_h3)
            self.b_h3 -= self.lr * db_h3
            self.W_h4 -= self.lr * (dW_h4 + decay * self.W_h4)
            self.b_h4 -= self.lr * db_h4
            
            self.W2 -= self.lr * (dW2 + decay * self.W2)
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * (dW1 + decay * self.W1)
            self.b1 -= self.lr * db1

def main():
    print("=" * 80)
    print("STAGE 17 - SCRIPT 006: MINIMAL MULTITASK STRUCTURAL MODEL (M0 - M3)")
    print("=" * 80)

    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    features_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")

    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_feat = pd.read_parquet(features_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    df_edges = pd.read_parquet(edges_p)

    dev_pairs = df_rep[df_rep['is_dev_pool']].index.tolist()
    print(f"Loaded {len(dev_pairs)} development pairs across {df_rep.loc[dev_pairs, 'WT_PDB'].nunique()} WT complexes.")

    # Calculate pair-level contact-loss and contact-gain rates
    loss_rates = {}
    gain_rates = {}
    for pid in dev_pairs:
        pe = df_edges[df_edges['pair_id'] == pid]
        wt_conts = pe[pe['INPUT_wt_is_contact'] == 1]
        wt_non = pe[pe['INPUT_wt_is_contact'] == 0]
        loss_rates[pid] = float(wt_conts['TARGET_y_loss'].mean()) if len(wt_conts) > 0 else 0.0
        gain_rates[pid] = float(wt_non['TARGET_y_gain'].mean()) if len(wt_non) > 0 else 0.0

    df_rep['loss_rate'] = pd.Series(loss_rates)
    df_rep['gain_rate'] = pd.Series(gain_rates)

    dev_sub = df_rep.loc[dev_pairs].copy()
    feat_cols = [c for c in df_feat.columns if c.startswith("INPUT_")]
    X_dev_raw = df_feat.loc[dev_pairs, feat_cols].values
    scaler = StandardScaler()
    X_dev = scaler.fit_transform(X_dev_raw)

    y1 = dev_sub['internal_deformation_repaired'].values
    y2 = dev_sub['loss_rate'].values
    y3 = dev_sub['gain_rate'].values
    y4 = dev_sub['ca_displacement_repaired'].values

    # Handle any NaNs in y1/y4 by replacing with column median for training
    y1_clean = np.where(np.isnan(y1), np.nanmedian(y1), y1)
    y4_clean = np.where(np.isnan(y4), np.nanmedian(y4), y4)

    fold_col = df_splits.loc[dev_pairs, 'split_a_complex_fold'].values
    folds = sorted([f for f in np.unique(fold_col) if f >= 0])

    results = []

    # ----------------------------------------------------
    # M0: Independent Specialist Models (B4 GBDT)
    # ----------------------------------------------------
    print("\n--- Evaluating M0: Independent Specialist Models ---")
    oof_m0_p1 = np.zeros(len(dev_sub))
    oof_m0_p2 = np.zeros(len(dev_sub))
    oof_m0_p3 = np.zeros(len(dev_sub))
    oof_m0_p4 = np.zeros(len(dev_sub))

    for f in folds:
        tr = (fold_col != f)
        te = (fold_col == f)

        # Head 1: Internal Deformation
        m1 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
        m1.fit(X_dev[tr], y1_clean[tr])
        oof_m0_p1[te] = m1.predict(X_dev[te])

        # Head 2: Loss Rate
        m2 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
        m2.fit(X_dev[tr], y2[tr])
        oof_m0_p2[te] = m2.predict(X_dev[te])

        # Head 3: Gain Rate
        m3 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
        m3.fit(X_dev[tr], y3[tr])
        oof_m0_p3[te] = m3.predict(X_dev[te])

        # Head 4: Ca Displacement
        m4 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
        m4.fit(X_dev[tr], y4_clean[tr])
        oof_m0_p4[te] = m4.predict(X_dev[te])

    m_h1_m0 = compute_continuous_metrics(y1, oof_m0_p1)
    m_h2_m0 = compute_prob_metrics(y2, oof_m0_p2)
    m_h3_m0 = compute_prob_metrics(y3, oof_m0_p3)
    m_h4_m0 = compute_continuous_metrics(y4, oof_m0_p4)

    results.append({'Model_ID': 'M0_Independent', 'Head_1_Deform_MAE': m_h1_m0['mae'], 'Head_1_Deform_Pearson': m_h1_m0['pearson_r'],
                    'Head_2_Loss_AUROC': m_h2_m0['auroc'], 'Head_2_Loss_AUPRC': m_h2_m0['auprc'],
                    'Head_3_Gain_AUROC': m_h3_m0['auroc'], 'Head_3_Gain_AUPRC': m_h3_m0['auprc'],
                    'Head_4_Ca_MAE': m_h4_m0['mae'], 'Head_4_Ca_Pearson': m_h4_m0['pearson_r']})
    print(f"M0: Deform MAE={m_h1_m0['mae']:.3f}, r={m_h1_m0['pearson_r']:+.3f} | Ca MAE={m_h4_m0['mae']:.3f}, r={m_h4_m0['pearson_r']:+.3f} | Loss AUROC={m_h2_m0['auroc']:.3f} | Gain AUROC={m_h3_m0['auroc']:.3f}")

    # ----------------------------------------------------
    # M1: Shared Trunk + 4 Heads (Preregistered Weights)
    # ----------------------------------------------------
    weight_configs = [
        ('M1_ConfigA_EqualWeights', [1.0, 1.0, 1.0, 1.0]),
        ('M1_ConfigB_GeometryHeavy', [2.0, 0.5, 0.5, 2.0]),
        ('M1_ConfigC_EdgeHeavy', [0.5, 2.0, 2.0, 0.5])
    ]

    for cfg_name, w in weight_configs:
        oof_p1 = np.zeros(len(dev_sub))
        oof_p2 = np.zeros(len(dev_sub))
        oof_p3 = np.zeros(len(dev_sub))
        oof_p4 = np.zeros(len(dev_sub))

        for f in folds:
            tr = (fold_col != f)
            te = (fold_col == f)
            net = MultitaskNetwork(in_dim=X_dev.shape[1], h1=32, h2=16, lr=0.01, epochs=200, weights=w)
            net.fit(X_dev[tr], y1_clean[tr], y2[tr], y3[tr], y4_clean[tr])
            p1, p2, p3, p4 = net.forward(X_dev[te])
            oof_p1[te] = p1
            oof_p2[te] = p2
            oof_p3[te] = p3
            oof_p4[te] = p4

        m_h1 = compute_continuous_metrics(y1, oof_p1)
        m_h2 = compute_prob_metrics(y2, oof_p2)
        m_h3 = compute_prob_metrics(y3, oof_p3)
        m_h4 = compute_continuous_metrics(y4, oof_p4)

        results.append({'Model_ID': cfg_name, 'Head_1_Deform_MAE': m_h1['mae'], 'Head_1_Deform_Pearson': m_h1['pearson_r'],
                        'Head_2_Loss_AUROC': m_h2['auroc'], 'Head_2_Loss_AUPRC': m_h2['auprc'],
                        'Head_3_Gain_AUROC': m_h3['auroc'], 'Head_3_Gain_AUPRC': m_h3['auprc'],
                        'Head_4_Ca_MAE': m_h4['mae'], 'Head_4_Ca_Pearson': m_h4['pearson_r']})
        print(f"{cfg_name}: Deform MAE={m_h1['mae']:.3f}, r={m_h1['pearson_r']:+.3f} | Ca MAE={m_h4['mae']:.3f}, r={m_h4_m0['pearson_r']:+.3f}")

    # ----------------------------------------------------
    # M2: Shared Trunk + Task-Specific Calibration
    # ----------------------------------------------------
    print("\n--- Evaluating M2: Shared Trunk + Task-Specific Calibration ---")
    oof_p1_m2 = np.zeros(len(dev_sub))
    oof_p2_m2 = np.zeros(len(dev_sub))
    oof_p3_m2 = np.zeros(len(dev_sub))
    oof_p4_m2 = np.zeros(len(dev_sub))

    for f in folds:
        tr = (fold_col != f)
        te = (fold_col == f)
        net = MultitaskNetwork(in_dim=X_dev.shape[1], h1=32, h2=16, lr=0.01, epochs=200, weights=[1.0, 1.0, 1.0, 1.0])
        net.fit(X_dev[tr], y1_clean[tr], y2[tr], y3[tr], y4_clean[tr])
        
        tr_p1, tr_p2, tr_p3, tr_p4 = net.forward(X_dev[tr])
        te_p1, te_p2, te_p3, te_p4 = net.forward(X_dev[te])
        
        # Linear residual calibration for continuous heads
        reg_c1 = Ridge(alpha=1.0).fit(tr_p1.reshape(-1, 1), y1_clean[tr])
        oof_p1_m2[te] = reg_c1.predict(te_p1.reshape(-1, 1))
        
        reg_c4 = Ridge(alpha=1.0).fit(tr_p4.reshape(-1, 1), y4_clean[tr])
        oof_p4_m2[te] = reg_c4.predict(te_p4.reshape(-1, 1))
        
        # Logistic calibration for probability heads
        clf_c2 = LogisticRegression(C=1.0).fit(tr_p2.reshape(-1, 1), (y2[tr] >= np.median(y2[tr])).astype(int))
        oof_p2_m2[te] = clf_c2.predict_proba(te_p2.reshape(-1, 1))[:, 1]
        
        clf_c3 = LogisticRegression(C=1.0).fit(tr_p3.reshape(-1, 1), (y3[tr] >= np.median(y3[tr])).astype(int))
        oof_p3_m2[te] = clf_c3.predict_proba(te_p3.reshape(-1, 1))[:, 1]

    m_h1_m2 = compute_continuous_metrics(y1, oof_p1_m2)
    m_h2_m2 = compute_prob_metrics(y2, oof_p2_m2)
    m_h3_m2 = compute_prob_metrics(y3, oof_p3_m2)
    m_h4_m2 = compute_continuous_metrics(y4, oof_p4_m2)

    results.append({'Model_ID': 'M2_Calibrated', 'Head_1_Deform_MAE': m_h1_m2['mae'], 'Head_1_Deform_Pearson': m_h1_m2['pearson_r'],
                    'Head_2_Loss_AUROC': m_h2_m2['auroc'], 'Head_2_Loss_AUPRC': m_h2_m2['auprc'],
                    'Head_3_Gain_AUROC': m_h3_m2['auroc'], 'Head_3_Gain_AUPRC': m_h3_m2['auprc'],
                    'Head_4_Ca_MAE': m_h4_m2['mae'], 'Head_4_Ca_Pearson': m_h4_m2['pearson_r']})
    print(f"M2: Deform MAE={m_h1_m2['mae']:.3f}, r={m_h1_m2['pearson_r']:+.3f} | Ca MAE={m_h4_m2['mae']:.3f}, r={m_h4_m2['pearson_r']:+.3f}")

    # ----------------------------------------------------
    # M3: Shared Representation + Uncertainty Weighting
    # ----------------------------------------------------
    print("\n--- Evaluating M3: Uncertainty Weighting ---")
    oof_p1_m3 = np.zeros(len(dev_sub))
    oof_p2_m3 = np.zeros(len(dev_sub))
    oof_p3_m3 = np.zeros(len(dev_sub))
    oof_p4_m3 = np.zeros(len(dev_sub))

    for f in folds:
        tr = (fold_col != f)
        te = (fold_col == f)
        net = MultitaskNetwork(in_dim=X_dev.shape[1], h1=32, h2=16, lr=0.01, epochs=200, use_uncertainty=True)
        net.fit(X_dev[tr], y1_clean[tr], y2[tr], y3[tr], y4_clean[tr])
        p1, p2, p3, p4 = net.forward(X_dev[te])
        oof_p1_m3[te] = p1
        oof_p2_m3[te] = p2
        oof_p3_m3[te] = p3
        oof_p4_m3[te] = p4

    m_h1_m3 = compute_continuous_metrics(y1, oof_p1_m3)
    m_h2_m3 = compute_prob_metrics(y2, oof_p2_m3)
    m_h3_m3 = compute_prob_metrics(y3, oof_p3_m3)
    m_h4_m3 = compute_continuous_metrics(y4, oof_p4_m3)

    results.append({'Model_ID': 'M3_Uncertainty_Weighted', 'Head_1_Deform_MAE': m_h1_m3['mae'], 'Head_1_Deform_Pearson': m_h1_m3['pearson_r'],
                    'Head_2_Loss_AUROC': m_h2_m3['auroc'], 'Head_2_Loss_AUPRC': m_h2_m3['auprc'],
                    'Head_3_Gain_AUROC': m_h3_m3['auroc'], 'Head_3_Gain_AUPRC': m_h3_m3['auprc'],
                    'Head_4_Ca_MAE': m_h4_m3['mae'], 'Head_4_Ca_Pearson': m_h4_m3['pearson_r']})
    print(f"M3: Deform MAE={m_h1_m3['mae']:.3f}, r={m_h1_m3['pearson_r']:+.3f} | Ca MAE={m_h4_m3['mae']:.3f}, r={m_h4_m3['pearson_r']:+.3f}")

    df_out = pd.DataFrame(results)
    out_csv = Path("results/stage17/STAGE17_MULTITASK_METRICS.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved multitask metrics to {out_csv}")

if __name__ == '__main__':
    main()
