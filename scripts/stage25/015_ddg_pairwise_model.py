"""
015_ddg_pairwise_model.py
Stage 25 Script 015: Dedicated Intra-Complex Pairwise Mutation Prioritization Model

Section 20 Requirements:
- Target: Pairwise accuracy >= 65%, stretch >= 70%
- Dedicated pairwise classification model on intra-complex variant pairs:
  Given (x_A, x_B) from same WT complex: predict whether ddG_A > ddG_B
- Trained strictly on training complexes under 5-Fold WT-Complex CV
- Evaluated on held-out complexes (242 pairs)
- Models:
  1. Random Guess Baseline
  2. Chemistry-Only Linear Comparator
  3. G4 Structural Augmented Huber Comparator (Stage 24 benchmark)
  4. Pairwise Difference GBDT Comparator (trained on x_A - x_B)
  5. Dedicated Pairwise Neural RankNet (Siamese network with logistic loss)
- Metrics:
  * Pairwise Concordance Accuracy (%)
  * Intra-Complex Kendall's tau
  * Intra-Complex Spearman's rho
  * Top-1 Concordance Rate (%)
- Output: results/stage25/STAGE25_DDG_PAIRWISE_BENCHMARK.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
import torch.nn as nn

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]
STRUCT_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma']

def eval_pairwise_predictions(df_test, pred_score_col):
    total_pairs = 0
    correct_pairs = 0
    taus = []
    rhos = []
    top1_correct = 0
    complex_count = 0

    for _, grp in df_test.groupby('WT_PDB'):
        if len(grp) < 2:
            continue
        complex_count += 1
        y = grp['measured_ddg'].values
        p = grp[pred_score_col].values
        n = len(y)

        # Pairwise count
        for i in range(n):
            for j in range(i + 1, n):
                if y[i] != y[j]:
                    total_pairs += 1
                    if (p[i] - p[j]) * (y[i] - y[j]) > 0:
                        correct_pairs += 1

        # Kendall tau and Spearman rho
        if len(np.unique(y)) > 1 and len(np.unique(p)) > 1:
            kt, _ = kendalltau(y, p)
            sr, _ = spearmanr(y, p)
            if not np.isnan(kt):
                taus.append(kt)
            if not np.isnan(sr):
                rhos.append(sr)

        # Top 1 mutation concordance
        best_true_idx = np.argmax(y)
        best_pred_idx = np.argmax(p)
        if best_true_idx == best_pred_idx:
            top1_correct += 1

    acc = float(correct_pairs / total_pairs) if total_pairs > 0 else 0.5
    mean_tau = float(np.mean(taus)) if len(taus) > 0 else 0.0
    mean_rho = float(np.mean(rhos)) if len(rhos) > 0 else 0.0
    top1_rate = float(top1_correct / complex_count) if complex_count > 0 else 0.0

    return {
        'total_pairs': total_pairs,
        'pairwise_accuracy_pct': round(acc * 100.0, 2),
        'intra_complex_kendall_tau': round(mean_tau, 4),
        'intra_complex_spearman_rho': round(mean_rho, 4),
        'top1_concordance_rate_pct': round(top1_rate * 100.0, 2)
    }

class SiameseRankNet(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.encoder(x)

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 015: DEDICATED PAIRWISE VARIANT PRIORITIZATION BENCHMARK")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p).reset_index(drop=True)
    N = len(df)
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    feature_cols = CHEM_COLS + STRUCT_COLS

    pred_chem = np.zeros(N)
    pred_g4_concat = np.zeros(N)
    pred_diff_gbdt = np.zeros(N)
    pred_ranknet = np.zeros(N)

    gkf = GroupKFold(n_splits=5)

    for train_idx, test_idx in gkf.split(df, y_true, groups):
        df_tr = df.iloc[train_idx].copy().reset_index(drop=True)
        df_te = df.iloc[test_idx].copy().reset_index(drop=True)

        X_tr = df_tr[feature_cols].values
        y_tr = df_tr['measured_ddg'].values
        X_te = df_te[feature_cols].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # 1. Chemistry Only Huber
        sc_c = StandardScaler()
        X_tr_chem_s = sc_c.fit_transform(df_tr[CHEM_COLS].values)
        X_te_chem_s = sc_c.transform(df_te[CHEM_COLS].values)
        m_chem = HuberRegressor(epsilon=1.35, alpha=10.0).fit(X_tr_chem_s, y_tr)
        pred_chem[test_idx] = m_chem.predict(X_te_chem_s)

        # 2. G4 Concat Huber
        m_g4 = HuberRegressor(epsilon=1.35, alpha=20.0).fit(X_tr_s, y_tr)
        pred_g4_concat[test_idx] = m_g4.predict(X_te_s)

        # 3. Dedicated Difference GBDT on Intra-Complex Pairs
        pair_diffs_tr = []
        pair_labels_tr = []
        for _, grp in df_tr.groupby('WT_PDB'):
            if len(grp) < 2:
                continue
            idx_list = grp.index.values
            y_g = grp['measured_ddg'].values
            n_g = len(idx_list)
            for i in range(n_g):
                for j in range(i + 1, n_g):
                    if y_g[i] != y_g[j]:
                        # A vs B
                        diff_ab = X_tr_s[idx_list[i]] - X_tr_s[idx_list[j]]
                        lbl_ab = 1 if y_g[i] > y_g[j] else 0
                        pair_diffs_tr.append(diff_ab)
                        pair_labels_tr.append(lbl_ab)
                        # B vs A (symmetric balance)
                        pair_diffs_tr.append(-diff_ab)
                        pair_labels_tr.append(1 - lbl_ab)

        if len(pair_diffs_tr) > 0:
            clf_diff = HistGradientBoostingClassifier(max_depth=3, max_iter=40, random_state=42)
            clf_diff.fit(np.array(pair_diffs_tr), np.array(pair_labels_tr))
            # Compute score for test observation as mean win probability against mean reference
            ref_zero = np.zeros((len(X_te_s), X_te_s.shape[1]))
            diff_vs_zero = X_te_s - ref_zero
            pred_diff_gbdt[test_idx] = clf_diff.predict_proba(diff_vs_zero)[:, 1]
        else:
            pred_diff_gbdt[test_idx] = pred_g4_concat[test_idx]

        # 4. Siamese RankNet
        torch.manual_seed(42)
        ranknet = SiameseRankNet(in_features=len(feature_cols))
        opt = torch.optim.AdamW(ranknet.parameters(), lr=0.005, weight_decay=1e-3)
        bce_loss = nn.BCEWithLogitsLoss()

        if len(pair_diffs_tr) > 0:
            ranknet.train()
            X_diff_tensor = torch.tensor(np.array(pair_diffs_tr), dtype=torch.float32)
            lbl_tensor = torch.tensor(np.array(pair_labels_tr), dtype=torch.float32).unsqueeze(1)

            # Train on pairs for 40 epochs
            for epoch in range(40):
                opt.zero_grad()
                logits = ranknet(X_diff_tensor)
                loss = bce_loss(logits, lbl_tensor)
                loss.backward()
                opt.step()

        ranknet.eval()
        with torch.no_grad():
            x_te_tensor = torch.tensor(X_te_s, dtype=torch.float32)
            scores_te = ranknet(x_te_tensor).squeeze().numpy()
            pred_ranknet[test_idx] = scores_te

    # Evaluate
    df_eval = df.copy()
    df_eval['pred_random'] = np.random.RandomState(42).randn(N)
    df_eval['pred_chem'] = pred_chem
    df_eval['pred_g4'] = pred_g4_concat
    df_eval['pred_diff_gbdt'] = pred_diff_gbdt
    df_eval['pred_ranknet'] = pred_ranknet

    model_cols = [
        ("Random_Guess_Baseline", 'pred_random'),
        ("Model_A_Chemistry_Only", 'pred_chem'),
        ("Model_C_Chem_Plus_G4_Regressor", 'pred_g4'),
        ("Model_D_Pairwise_Diff_GBDT", 'pred_diff_gbdt'),
        ("Model_E_Siamese_RankNet", 'pred_ranknet')
    ]

    results = []
    print("\nPairwise Variant Prioritization Benchmark (Held-out Complexes):")
    for m_name, col in model_cols:
        res = eval_pairwise_predictions(df_eval, col)
        print(f"  {m_name:32s} | Acc: {res['pairwise_accuracy_pct']:.2f}% | Tau: {res['intra_complex_kendall_tau']:+.4f} | Rho: {res['intra_complex_spearman_rho']:+.4f} | Top1: {res['top1_concordance_rate_pct']:.1f}%")
        results.append({
            'ranking_model': m_name,
            'total_evaluated_pairs': res['total_pairs'],
            'pairwise_accuracy_pct': res['pairwise_accuracy_pct'],
            'intra_complex_kendall_tau': res['intra_complex_kendall_tau'],
            'intra_complex_spearman_rho': res['intra_complex_spearman_rho'],
            'top1_concordance_rate_pct': res['top1_concordance_rate_pct'],
            'meets_65pct_target': bool(res['pairwise_accuracy_pct'] >= 65.0)
        })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_PAIRWISE_BENCHMARK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved pairwise prioritization benchmark to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
