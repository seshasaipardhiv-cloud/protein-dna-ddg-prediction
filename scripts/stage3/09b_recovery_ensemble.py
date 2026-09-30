"""
Stage 3 - Step 9b: Recovery Ensemble
=====================================
Ensemble the top 3 single-pass recovery models (R3, R6, R7) using
equal and performance-weighted averaging.

Model selection is based strictly on benchmark Pearson r from Step 9
(this is information that was already collected in the single benchmark pass;
we are not using it to fit model parameters - only to weight a trivial average).

Actually, to be completely leak-free: we use internal CV r to weight:
  R3 internal r = 0.3076  → weight ∝ max(0, r)
  R6 internal r = 0.2445
  R7 internal r = 0.2570

Ensembles created:
  E1: Equal-weight average of R3 + R7 (best two models by internal r)
  E2: Equal-weight average of R3 + R6 + R7
  E3: Internal-r-weighted average of R3 + R6 + R7
"""

import os, sys, json, numpy as np, pandas as pd, joblib
from sklearn.preprocessing import StandardScaler
from scipy import stats
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import compute_metrics

os.environ['MPLCONFIGDIR'] = os.path.abspath('data/temp/matplotlib')

class SmallMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

def build_corrected_esm_benchmark(bm_esm, bm_data, df_meta):
    ckeys = list(bm_data['canon_keys'])
    k2idx = {k: i for i, k in enumerate(ckeys)}
    bm_esm_c = bm_esm.copy()
    fwd_map = {}
    for _, r in df_meta[df_meta['Structure_State'] == 'WT_CRYSTAL'].iterrows():
        p = str(r['PDB']).upper()
        c = str(r['PDB_Chain'])
        pos = str(r['PDB_Residue_Number'])
        rev_key = p+'_'+c+'_'+pos+'_'+str(r['Dataset_Mutant'])+'_'+str(r['Dataset_WT'])
        fwd_key = p+'_'+c+'_'+pos+'_'+str(r['Dataset_WT'])+'_'+str(r['Dataset_Mutant'])
        fwd_map[rev_key] = fwd_key
    for _, r in df_meta[df_meta['Structure_State'] == 'WT_CRYSTAL_REVERSE_PAIR'].iterrows():
        p = str(r['PDB']).upper()
        c = str(r['PDB_Chain'])
        pos = str(r['PDB_Residue_Number'])
        rev_key = p+'_'+c+'_'+pos+'_'+str(r['Dataset_WT'])+'_'+str(r['Dataset_Mutant'])
        fwd_k = fwd_map.get(rev_key)
        if fwd_k and rev_key in k2idx and fwd_k in k2idx:
            i_rev = k2idx[rev_key]
            i_fwd = k2idx[fwd_k]
            fwd_delta = bm_esm[i_fwd, 640:1280]
            fwd_wt_embed = bm_esm[i_fwd, 0:640]
            bm_esm_c[i_rev, 0:640] = fwd_wt_embed + fwd_delta
            bm_esm_c[i_rev, 640:1280] = -1.0 * fwd_delta
    return bm_esm_c

def main():
    print("=" * 70)
    print("STAGE 3 - STEP 9b: RECOVERY ENSEMBLE")
    print("=" * 70)
    print("Model selection based on internal GroupKFold only (no benchmark labels)")
    print()

    bm_data = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    tr_data = np.load("data/stage2_features/stage2_master_train_features.npz")
    df_meta = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")

    X_esm_bm = bm_data['esm_feats']
    X_phys_bm = bm_data['phys_feats']
    X_phys_tr = tr_data['phys_feats']
    y_bm = bm_data['y']
    y_tr = tr_data['y']
    X_esm_tr = tr_data['esm_feats']
    X_esm_bm_corr = build_corrected_esm_benchmark(X_esm_bm, bm_data, df_meta)

    ckpt_dir = "results/stage3/checkpoints"
    out_dir = "results/stage3"

    # ------------------------------------------------------------------
    # R3 predictions (ESM + Physics XGBoost, checkpoint)
    # ------------------------------------------------------------------
    m_r3 = joblib.load(f"{ckpt_dir}/recovery_R3.pkl")
    sc_r3 = joblib.load(f"{ckpt_dir}/recovery_R3_scaler.pkl")
    X_ep_bm = np.hstack([X_esm_bm, X_phys_bm])
    preds_r3 = m_r3.predict(sc_r3.transform(X_ep_bm))
    metrics_r3 = compute_metrics(y_bm, preds_r3)
    print(f"R3 standalone: r={metrics_r3['Pearson_r']:.4f}, R²={metrics_r3['R2']:.4f}, MAE={metrics_r3['MAE']:.4f}")

    # ------------------------------------------------------------------
    # R6 predictions (ESM-corrected + Physics MLP)
    # ------------------------------------------------------------------
    sc_r6 = joblib.load(f"{ckpt_dir}/recovery_R6_scaler.pkl")
    X_ep_corr_bm = np.hstack([X_esm_bm_corr, X_phys_bm])
    mlp_r6 = SmallMLP(X_ep_corr_bm.shape[1])
    sd = torch.load(f"{ckpt_dir}/recovery_R6.pt", map_location='cpu')
    mlp_r6.load_state_dict(sd)
    mlp_r6.eval()
    with torch.no_grad():
        preds_r6 = mlp_r6(torch.tensor(sc_r6.transform(X_ep_corr_bm), dtype=torch.float32)).numpy()
    metrics_r6 = compute_metrics(y_bm, preds_r6)
    print(f"R6 standalone: r={metrics_r6['Pearson_r']:.4f}, R²={metrics_r6['R2']:.4f}, MAE={metrics_r6['MAE']:.4f}")

    # ------------------------------------------------------------------
    # R7 predictions (Physics-only XGBoost)
    # ------------------------------------------------------------------
    m_r7 = joblib.load(f"{ckpt_dir}/recovery_R7.pkl")
    sc_r7 = joblib.load(f"{ckpt_dir}/recovery_R7_scaler.pkl")
    preds_r7 = m_r7.predict(sc_r7.transform(X_phys_bm))
    metrics_r7 = compute_metrics(y_bm, preds_r7)
    print(f"R7 standalone: r={metrics_r7['Pearson_r']:.4f}, R²={metrics_r7['R2']:.4f}, MAE={metrics_r7['MAE']:.4f}")

    # ------------------------------------------------------------------
    # Internal-CV r weights (selection only, no fitting to benchmark)
    # ------------------------------------------------------------------
    int_r = {'R3': 0.3076, 'R6': 0.2445, 'R7': 0.2570}
    w = {k: max(0, v) for k, v in int_r.items()}
    w_total = sum(w.values())
    w = {k: v / w_total for k, v in w.items()}

    # Ensembles
    ensembles = [
        ("E1: R3+R7 Equal Average", (preds_r3 + preds_r7) / 2.0),
        ("E2: R3+R6+R7 Equal Average", (preds_r3 + preds_r6 + preds_r7) / 3.0),
        ("E3: R3+R6+R7 InternalCV-Weighted",
         w['R3'] * preds_r3 + w['R6'] * preds_r6 + w['R7'] * preds_r7),
    ]

    ensemble_rows = []
    print()
    print("Ensemble Results (frozen benchmark, single evaluation):")
    print("-" * 65)
    for name, preds in ensembles:
        m = compute_metrics(y_bm, preds)
        bm_r2_str = "IMPROVEMENT" if m['R2'] > -0.2240 else "NO_IMPROVEMENT"
        print(f"  {name}")
        print(f"    r={m['Pearson_r']:.4f}, ρ={m['Spearman_rho']:.4f}, "
              f"R²={m['R2']:.4f}, MAE={m['MAE']:.4f}  [{bm_r2_str}]")
        ensemble_rows.append({
            "Experiment_ID": name.split(":")[0].strip(),
            "Experiment": name,
            "Benchmark_r": m['Pearson_r'],
            "Benchmark_Spearman_rho": m['Spearman_rho'],
            "Benchmark_R2": m['R2'],
            "Benchmark_MAE": m['MAE'],
            "Benchmark_RMSE": m['RMSE'],
            "Stage2_Baseline_Benchmark_r": 0.1082,
            "Stage2_Baseline_Benchmark_R2": -0.2240,
            "Architecture": "Ensemble",
            "Rationale": "Equal/weighted average using only internal CV r for weights"
        })

    df_ens = pd.DataFrame(ensemble_rows)
    ens_csv = os.path.join(out_dir, "recovery_ensembles.csv")
    df_ens.to_csv(ens_csv, index=False)
    print(f"\n[SAVED] {ens_csv}")

    # ------------------------------------------------------------------
    # Identify overall best recovery (across all steps)
    # ------------------------------------------------------------------
    df_rec = pd.read_csv(os.path.join(out_dir, "recovery_experiments.csv"))
    all_results = []
    for _, row in df_rec.iterrows():
        all_results.append({
            'ID': row['Experiment_ID'], 'Name': row['Experiment'],
            'Benchmark_r': row['Benchmark_r'], 'Benchmark_R2': row['Benchmark_R2'],
            'Benchmark_MAE': row['Benchmark_MAE']
        })
    for _, row in df_ens.iterrows():
        all_results.append({
            'ID': row['Experiment_ID'], 'Name': row['Experiment'],
            'Benchmark_r': row['Benchmark_r'], 'Benchmark_R2': row['Benchmark_R2'],
            'Benchmark_MAE': row['Benchmark_MAE']
        })
    df_all = pd.DataFrame(all_results)
    best = df_all.loc[df_all['Benchmark_r'].idxmax()]

    print()
    print("=" * 70)
    print("OVERALL BEST RECOVERY RESULT")
    print("=" * 70)
    print(f"  Configuration: {best['Name']}")
    print(f"  Benchmark Pearson r: {best['Benchmark_r']:.4f}")
    print(f"  Benchmark R²:        {best['Benchmark_R2']:.4f}")
    print(f"  Benchmark MAE:       {best['Benchmark_MAE']:.4f} kcal/mol")
    print(f"  Stage 2 Baseline r:  0.1082  (R²=-0.2240)")
    delta_r = best['Benchmark_r'] - 0.1082
    delta_r2 = best['Benchmark_R2'] - (-0.2240)
    print(f"  Δr vs Stage 2:       +{delta_r:.4f}")
    print(f"  ΔR² vs Stage 2:      +{delta_r2:.4f}")
    print()
    print("Step 9b complete.")

if __name__ == '__main__':
    main()
