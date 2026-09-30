"""
Stage 4 - Step 5: Train Candidate Models (C1-C4) & Generate OOF Predictions
==========================================================================
Evaluates the 4 compact candidate representations using strict 5-fold PDB GroupKFold:
- C1: Physics-only XGBoost (38d)
- C2: Corrected ESM + Physics XGBoost (1280d ESM + 38d Phys)
- C3: Corrected ESM-antisymmetric + Physics MLP (SmallMLP, 1318d)
- C4: Mutation-centric invariant features + ESM (Physicochemical delta + BLOSUM62 + ESM delta)

Outputs:
- results/stage4/candidate_oof_predictions.csv
- results/stage4/candidate_models_oof_scorecard.csv
- results/stage4/checkpoints/c1_physics_xgb.pkl
- results/stage4/checkpoints/c2_esm_phys_xgb.pkl
- results/stage4/checkpoints/c3_esm_phys_mlp.pt
- results/stage4/checkpoints/c4_invariant_esm_xgb.pkl
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import compute_metrics

# Standard AA physicochemical scales
AA_PROPS = {
    # (Hydrophobicity Kyte-Doolittle, Charge pH 7.0, Volume A^3, pI, Polarity Zimmerman)
    'A': (1.8,   0.0,  88.6,  6.00, 0.0),
    'R': (-4.5,  1.0, 173.4, 10.76, 52.0),
    'N': (-3.5,  0.0, 114.1,  5.41, 3.38),
    'D': (-3.5, -1.0, 111.1,  2.77, 49.7),
    'C': (2.5,   0.0, 108.5,  5.07, 1.48),
    'Q': (-3.5,  0.0, 143.8,  5.65, 3.53),
    'E': (-3.5, -1.0, 138.4,  3.22, 49.9),
    'G': (-0.4,  0.0,  60.1,  5.97, 0.0),
    'H': (-3.2,  0.1, 153.2,  7.59, 51.6),
    'I': (4.5,   0.0, 166.7,  6.02, 0.13),
    'L': (3.8,   0.0, 166.7,  5.98, 0.13),
    'K': (-3.9,  1.0, 168.6,  9.74, 49.5),
    'M': (1.9,   0.0, 162.9,  5.74, 1.43),
    'F': (2.8,   0.0, 189.9,  5.48, 0.35),
    'P': (-1.6,  0.0, 112.7,  6.30, 1.58),
    'S': (-0.8,  0.0,  89.0,  5.68, 1.67),
    'T': (-0.7,  0.0, 116.1,  5.60, 1.66),
    'W': (-0.9,  0.0, 227.8,  5.89, 2.10),
    'Y': (-1.3,  0.0, 193.6,  5.66, 1.61),
    'V': (4.2,   0.0, 140.0,  5.96, 0.13),
}

BLOSUM62_DIAG = {
    'A': 4, 'R': 5, 'N': 6, 'D': 6, 'C': 9, 'Q': 5, 'E': 5, 'G': 6,
    'H': 8, 'I': 4, 'L': 4, 'K': 5, 'M': 5, 'F': 6, 'P': 7, 'S': 4,
    'T': 5, 'W': 11, 'Y': 7, 'V': 4
}

# Simplified BLOSUM62 pair lookup
BLOSUM62_PAIRS = {
    ('A','G'): 0, ('A','V'): 0, ('A','I'): -1, ('A','L'): -1, ('A','M'): -1,
    ('R','K'): 2, ('R','Q'): 1, ('R','E'): 0, ('R','H'): 0,
    ('D','E'): 2, ('D','N'): 1, ('N','Q'): 0, ('N','S'): 1,
    ('I','V'): 3, ('I','L'): 2, ('I','M'): 1, ('L','V'): 1, ('L','M'): 2,
    ('F','Y'): 3, ('F','W'): 1, ('Y','W'): 2, ('S','T'): 1,
}

def get_blosum62(wt, mut):
    if wt == mut:
        return BLOSUM62_DIAG.get(wt, 4)
    p1 = (wt, mut)
    p2 = (mut, wt)
    if p1 in BLOSUM62_PAIRS:
        return BLOSUM62_PAIRS[p1]
    if p2 in BLOSUM62_PAIRS:
        return BLOSUM62_PAIRS[p2]
    # Default penalty for dissimilar residues
    return -2

def build_mutation_invariant_features(df):
    """Build lightweight 10-dimensional mutation-centric invariant features."""
    feats = []
    for idx, r in df.iterrows():
        wt = str(r['wild_type']).upper().strip()
        mut = str(r['mutant']).upper().strip()
        p_wt = AA_PROPS.get(wt, (0.0, 0.0, 120.0, 6.0, 10.0))
        p_mut = AA_PROPS.get(mut, (0.0, 0.0, 120.0, 6.0, 10.0))
        
        d_hydro = p_mut[0] - p_wt[0]
        d_charge = p_mut[1] - p_wt[1]
        d_vol = p_mut[2] - p_wt[2]
        d_pi = p_mut[3] - p_wt[3]
        d_pol = p_mut[4] - p_wt[4]
        blosum = get_blosum62(wt, mut)
        is_ala = 1.0 if mut == 'A' else 0.0
        is_charge_flip = 1.0 if (p_wt[1] * p_mut[1] < 0) else 0.0
        abs_d_vol = abs(d_vol)
        abs_d_charge = abs(d_charge)
        
        feats.append([
            d_hydro, d_charge, d_vol, d_pi, d_pol,
            blosum, is_ala, is_charge_flip, abs_d_vol, abs_d_charge
        ])
    return np.array(feats, dtype=np.float32)

class SmallMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def train_mlp_fold(X_tr, y_tr, X_val, y_val, in_dim, epochs=40, seed=42):
    torch.manual_seed(seed)
    model = SmallMLP(in_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    ds_tr = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
    loader = DataLoader(ds_tr, batch_size=32, shuffle=True)
    
    model.train()
    for ep in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        val_pred = model(torch.tensor(X_val, dtype=torch.float32)).numpy()
    return model, val_pred

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 5: TRAIN CANDIDATE MODELS (C1-C4) & GENERATE OOF PREDICTIONS")
    print("=" * 75)

    os.makedirs("results/stage4/checkpoints", exist_ok=True)

    df_tr = pd.read_csv("data/expanded/expanded_train_pool.csv")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")

    X_esm = tr_feats['esm_feats']       # (1180, 1280)
    X_phys = tr_feats['phys_feats']     # (1180, 38)
    y = tr_feats['y']                   # (1180,)
    pdb_ids = df_tr['pdb_id'].values
    canon_keys = df_tr['canon_key'].values
    sources = df_tr['source'].values

    # Feature sets
    # C1: Physics only (38d)
    X_c1 = X_phys.copy()
    
    # C2: Corrected ESM + Physics (1280 + 38 = 1318d)
    X_c2 = np.hstack([X_esm, X_phys])
    
    # C3: Same feature vector for MLP (1318d)
    X_c3 = X_c2.copy()
    
    # C4: Invariant features (10d) + ESM mutation-site delta (640d: columns 640 to 1280)
    X_inv = build_mutation_invariant_features(df_tr) # (1180, 10)
    X_esm_delta = X_esm[:, 640:1280]                 # (1180, 640)
    X_c4 = np.hstack([X_inv, X_esm_delta])           # (1180, 650)

    print(f"Candidate feature dimensions:")
    print(f"  C1 (Physics XGBoost): {X_c1.shape[1]} features")
    print(f"  C2 (ESM + Phys XGBoost): {X_c2.shape[1]} features")
    print(f"  C3 (ESM + Phys MLP): {X_c3.shape[1]} features")
    print(f"  C4 (Invariant + ESM Delta): {X_c4.shape[1]} features")

    gkf = GroupKFold(n_splits=5)
    groups = pdb_ids

    oof_c1 = np.zeros(len(y))
    oof_c2 = np.zeros(len(y))
    oof_c3 = np.zeros(len(y))
    oof_c4 = np.zeros(len(y))

    print("\nRunning 5-fold PDB GroupKFold for all candidates...")
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_phys, y, groups)):
        print(f"  --- Fold {fold + 1}/5 (Train: {len(tr_idx)}, Val: {len(val_idx)}) ---")
        
        # C1: Physics XGBoost
        sc_c1 = StandardScaler()
        X_tr_c1 = sc_c1.fit_transform(X_c1[tr_idx])
        X_val_c1 = sc_c1.transform(X_c1[val_idx])
        m_c1 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=42+fold)
        m_c1.fit(X_tr_c1, y[tr_idx])
        oof_c1[val_idx] = m_c1.predict(X_val_c1)

        # C2: ESM + Physics XGBoost
        sc_c2 = StandardScaler()
        X_tr_c2 = sc_c2.fit_transform(X_c2[tr_idx])
        X_val_c2 = sc_c2.transform(X_c2[val_idx])
        m_c2 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=42+fold)
        m_c2.fit(X_tr_c2, y[tr_idx])
        oof_c2[val_idx] = m_c2.predict(X_val_c2)

        # C3: ESM + Physics MLP
        sc_c3 = StandardScaler()
        X_tr_c3 = sc_c3.fit_transform(X_c3[tr_idx])
        X_val_c3 = sc_c3.transform(X_c3[val_idx])
        _, val_pred_c3 = train_mlp_fold(X_tr_c3, y[tr_idx], X_val_c3, y[val_idx],
                                        in_dim=X_c3.shape[1], epochs=40, seed=42+fold)
        oof_c3[val_idx] = val_pred_c3

        # C4: Invariant + ESM Delta XGBoost
        sc_c4 = StandardScaler()
        X_tr_c4 = sc_c4.fit_transform(X_c4[tr_idx])
        X_val_c4 = sc_c4.transform(X_c4[val_idx])
        m_c4 = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=42+fold)
        m_c4.fit(X_tr_c4, y[tr_idx])
        oof_c4[val_idx] = m_c4.predict(X_val_c4)

    # Compute overall OOF metrics
    candidates_dict = {
        "C1: Physics-only XGBoost": oof_c1,
        "C2: Corrected ESM + Physics XGBoost": oof_c2,
        "C3: Corrected ESM-Antisymmetric + Physics MLP": oof_c3,
        "C4: Mutation-Centric Invariant + ESM": oof_c4,
    }

    scorecard_rows = []
    print("\n" + "=" * 75)
    print("INTERNAL 5-FOLD PDB GROUPKFOLD OOF SCORECARD:")
    print("=" * 75)
    for name, preds in candidates_dict.items():
        m = compute_metrics(y, preds)
        scorecard_rows.append({
            "Candidate": name,
            "Internal_Pearson_r": round(m['Pearson_r'], 4),
            "Internal_Spearman_rho": round(m['Spearman_rho'], 4),
            "Internal_R2": round(m['R2'], 4),
            "Internal_MAE": round(m['MAE'], 4),
            "Internal_RMSE": round(m['RMSE'], 4)
        })
        print(f"{name:45s} | r = {m['Pearson_r']:.4f} | Spearman = {m['Spearman_rho']:.4f} | R² = {m['R2']:.4f} | MAE = {m['MAE']:.4f}")

    df_scorecard = pd.DataFrame(scorecard_rows)
    out_scorecard = "results/stage4/candidate_models_oof_scorecard.csv"
    df_scorecard.to_csv(out_scorecard, index=False)
    print(f"\nSaved candidate scorecard to: {out_scorecard}")

    # Save OOF predictions table
    df_oof = pd.DataFrame({
        "canon_key": canon_keys,
        "pdb_id": pdb_ids,
        "source": sources,
        "y_true": y,
        "pred_C1": oof_c1,
        "pred_C2": oof_c2,
        "pred_C3": oof_c3,
        "pred_C4": oof_c4
    })
    out_oof = "results/stage4/candidate_oof_predictions.csv"
    df_oof.to_csv(out_oof, index=False)
    print(f"Saved OOF predictions table to: {out_oof}")

    # Fit final base models on all 1,180 data and save checkpoints
    print("\nFitting final base models on complete 1,180 training pool...")
    sc1 = StandardScaler().fit(X_c1)
    m1 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
    m1.fit(sc1.transform(X_c1), y)
    joblib.dump(m1, "results/stage4/checkpoints/c1_physics_xgb.pkl")
    joblib.dump(sc1, "results/stage4/checkpoints/c1_scaler.pkl")

    sc2 = StandardScaler().fit(X_c2)
    m2 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
    m2.fit(sc2.transform(X_c2), y)
    joblib.dump(m2, "results/stage4/checkpoints/c2_esm_phys_xgb.pkl")
    joblib.dump(sc2, "results/stage4/checkpoints/c2_scaler.pkl")

    sc3 = StandardScaler().fit(X_c3)
    torch.manual_seed(42)
    m3 = SmallMLP(X_c3.shape[1])
    opt3 = torch.optim.AdamW(m3.parameters(), lr=0.001, weight_decay=1e-4)
    crit3 = nn.MSELoss()
    ds_all = TensorDataset(torch.tensor(sc3.transform(X_c3), dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    ldr = DataLoader(ds_all, batch_size=32, shuffle=True)
    m3.train()
    for ep in range(40):
        for bx, by in ldr:
            opt3.zero_grad()
            crit3(m3(bx), by).backward()
            opt3.step()
    torch.save(m3.state_dict(), "results/stage4/checkpoints/c3_esm_phys_mlp.pt")
    joblib.dump(sc3, "results/stage4/checkpoints/c3_scaler.pkl")

    sc4 = StandardScaler().fit(X_c4)
    m4 = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
    m4.fit(sc4.transform(X_c4), y)
    joblib.dump(m4, "results/stage4/checkpoints/c4_invariant_esm_xgb.pkl")
    joblib.dump(sc4, "results/stage4/checkpoints/c4_scaler.pkl")

    print("[SUCCESS] All 4 candidate models trained, OOF predictions saved, and checkpoints exported.")

if __name__ == "__main__":
    main()
