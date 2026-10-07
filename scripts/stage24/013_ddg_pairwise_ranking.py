"""
013_ddg_pairwise_ranking.py
Stage 24 Script 013: Intra-Complex Pairwise Mutation Ranking Evaluation

Section 16 Requirements:
- Explicitly evaluate whether structural representations excel at variant prioritization:
  * For mutations within the same WT complex: evaluate DDG_A > DDG_B
  * Evaluated strictly on held-out complexes under 5-Fold WT-Complex CV
- Metrics:
  * Pairwise concordant pair classification accuracy
  * Kendall's tau rank correlation
  * Spearman's rho rank correlation
- Distinct ranking leaderboard (never conflated with scalar regression)
- Output: results/stage24/STAGE24_DDG_PAIRWISE_RANKING.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor
import torch
import torch.nn as nn

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]
G4_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain']
V0_COLS = ['v0_pred_deform', 'v0_pred_ca', 'v0_prob_loss', 'v0_prob_gain']

def eval_pairwise_concordance(df_test, pred_col, min_pairs=2):
    total_pairs = 0
    correct_pairs = 0
    complex_taus = []
    complex_rhos = []

    for pdb, grp in df_test.groupby('WT_PDB'):
        if len(grp) < min_pairs:
            continue
        y = grp['measured_ddg'].values
        p = grp[pred_col].values

        # Pairwise comparison
        n = len(y)
        for i in range(n):
            for j in range(i + 1, n):
                if y[i] != y[j]:
                    total_pairs += 1
                    if (p[i] - p[j]) * (y[i] - y[j]) > 0:
                        correct_pairs += 1

        # Kendall tau and Spearman rho within complex
        if len(np.unique(y)) > 1 and len(np.unique(p)) > 1:
            kt, _ = kendalltau(y, p)
            sr, _ = spearmanr(y, p)
            if not np.isnan(kt): complex_taus.append(kt)
            if not np.isnan(sr): complex_rhos.append(sr)

    acc = correct_pairs / total_pairs if total_pairs > 0 else 0.5
    mean_tau = float(np.mean(complex_taus)) if len(complex_taus) > 0 else 0.0
    mean_rho = float(np.mean(complex_rhos)) if len(complex_rhos) > 0 else 0.0

    return {
        'total_evaluated_pairs': total_pairs,
        'pairwise_accuracy': round(float(acc), 4),
        'mean_intra_complex_kendall_tau': round(mean_tau, 4),
        'mean_intra_complex_spearman_rho': round(mean_rho, 4)
    }

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 013: INTRA-COMPLEX PAIRWISE RANKING EVALUATION")
    print("=" * 80)

    rep_path = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(rep_path)
    N = len(df)
    y_ddg = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df, groups=groups))

    # Fit out-of-fold predictions for Chemistry, V0, G4, and RankNet
    p_chem = np.zeros(N)
    p_v0 = np.zeros(N)
    p_g4 = np.zeros(N)
    p_ranknet = np.zeros(N)

    X_chem = df[CHEM_COLS].values
    X_v0 = df[CHEM_COLS + V0_COLS].values
    X_g4 = df[CHEM_COLS + G4_COLS].values

    for tr, te in splits:
        # Chem
        sc_c = StandardScaler()
        reg_c = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0).fit(sc_c.fit_transform(X_chem[tr]), y_ddg[tr])
        p_chem[te] = reg_c.predict(sc_c.transform(X_chem[te]))

        # V0
        sc_v = StandardScaler()
        reg_v = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0).fit(sc_v.fit_transform(X_v0[tr]), y_ddg[tr])
        p_v0[te] = reg_v.predict(sc_v.transform(X_v0[te]))

        # G4
        sc_g = StandardScaler()
        reg_g = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0).fit(sc_g.fit_transform(X_g4[tr]), y_ddg[tr])
        p_g4[te] = reg_g.predict(sc_g.transform(X_g4[te]))

        # RankNet (Margin Ranking on Pairs)
        X_tr_sc = sc_g.transform(X_g4[tr])
        X_te_sc = sc_g.transform(X_g4[te])
        rank_model = nn.Sequential(nn.Linear(X_g4.shape[1], 16), nn.GELU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(rank_model.parameters(), lr=5e-3, weight_decay=1e-2)

        # Build training pairs within same complex
        tr_df = df.iloc[tr].reset_index(drop=True)
        pair_i, pair_j, pair_tgt = [], [], []
        for pdb, grp in tr_df.groupby('WT_PDB'):
            if len(grp) >= 2:
                idxs = grp.index.tolist()
                for i in range(len(idxs)):
                    for j in range(i+1, len(idxs)):
                        idx_i, idx_j = idxs[i], idxs[j]
                        if tr_df.loc[idx_i, 'measured_ddg'] != tr_df.loc[idx_j, 'measured_ddg']:
                            pair_i.append(idx_i)
                            pair_j.append(idx_j)
                            pair_tgt.append(1.0 if tr_df.loc[idx_i, 'measured_ddg'] > tr_df.loc[idx_j, 'measured_ddg'] else -1.0)

        if len(pair_i) > 0:
            X_i = torch.tensor(X_tr_sc[pair_i], dtype=torch.float32)
            X_j = torch.tensor(X_tr_sc[pair_j], dtype=torch.float32)
            y_tgt = torch.tensor(pair_tgt, dtype=torch.float32)
            rank_model.train()
            for ep in range(30):
                opt.zero_grad()
                s_i = rank_model(X_i).squeeze(-1)
                s_j = rank_model(X_j).squeeze(-1)
                loss = nn.MarginRankingLoss(margin=0.1)(s_i, s_j, y_tgt)
                loss.backward()
                opt.step()
        rank_model.eval()
        with torch.no_grad():
            p_ranknet[te] = rank_model(torch.tensor(X_te_sc, dtype=torch.float32)).squeeze(-1).numpy()

    df['pred_chem'] = p_chem
    df['pred_v0'] = p_v0
    df['pred_g4'] = p_g4
    df['pred_ranknet'] = p_ranknet

    models_to_eval = [
        ('Random_Guess_Baseline', lambda df: np.random.RandomState(42).randn(len(df))),
        ('Model_A_Chemistry_Only', lambda df: df['pred_chem']),
        ('Model_B_Chem_Plus_V0', lambda df: df['pred_v0']),
        ('Model_C_Chem_Plus_G4', lambda df: df['pred_g4']),
        ('Model_E_Pairwise_RankNet_G4', lambda df: df['pred_ranknet'])
    ]

    records = []

    print("\n--- Intra-Complex Pairwise Ranking Leaderboard ---")
    for name, pred_fn in models_to_eval:
        df['temp_pred'] = pred_fn(df)
        mets = eval_pairwise_concordance(df, 'temp_pred')
        print(f"  {name:30s} | Pairwise Acc={mets['pairwise_accuracy']*100:.2f}% | Mean Tau={mets['mean_intra_complex_kendall_tau']:+.4f} | Mean Rho={mets['mean_intra_complex_spearman_rho']:+.4f}")
        records.append({
            'ranking_model': name,
            **mets
        })

    df_out = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE24_DDG_PAIRWISE_RANKING.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Pairwise ranking benchmark saved to {out_csv}")

if __name__ == "__main__":
    main()
