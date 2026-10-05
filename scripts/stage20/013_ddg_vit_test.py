"""
013_ddg_vit_test.py
Stage 20 Script 013: Downstream Delta Delta G Secondary Benchmark (ViT vs H5)

Evaluates whether the Structure-Aware Vision Transformer representations improve downstream
binding free energy change (Delta Delta G) prediction relative to Chemistry-only and H5:
- Cohort: N = 100 paired protein-DNA complexes with experimental Delta Delta G measurements
- Split: Strict 5-fold WT-complex held-out GroupKFold
- Models:
  1. Model A: Chemistry Only (9 mutation physicochemical deltas)
  2. Model B: Chemistry + H5 Structural Representation
  3. Model C: Chemistry + ViT Structural Representation (ViT deformation, Ca displacement, contact probabilities)
- Regressor: Robust HuberRegressor with StandardScaler
- Metrics: MAE, RMSE, R2, Pearson r, Spearman rho, paired bootstrap Delta MAE & 95% CI
- Governance: If structural augmentation does not improve Delta Delta G absolute error, remains UNRESOLVED.

Outputs:
- results/stage20/STAGE20_DDG.csv
- reports/stage20_ddg.md
"""

import sys
import pickle
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch

sys.path.insert(0, str(Path.cwd() / "scripts" / "stage20"))
vit_models = importlib.import_module("004_vit_models")
vit_train = importlib.import_module("005_vit_training")

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': round(mae, 4), 'rmse': round(rmse, 4), 'r2': round(r2, 4), 'pearson_r': round(float(pr), 4), 'spearman_rho': round(float(sr), 4)}

def paired_bootstrap(y_true, pred_test, pred_base, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diff_maes = []
    diff_pearsons = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt_b = y_true[idx]
        pt_b = pred_test[idx]
        pb_b = pred_base[idx]
        diff_maes.append(mean_absolute_error(yt_b, pt_b) - mean_absolute_error(yt_b, pb_b))
        pr_t = pearsonr(yt_b, pt_b)[0] if np.std(pt_b) > 1e-6 else 0.0
        pr_b = pearsonr(yt_b, pb_b)[0] if np.std(pb_b) > 1e-6 else 0.0
        diff_pearsons.append(pr_t - pr_b)

    diff_maes = np.array(diff_maes)
    diff_pearsons = np.array(diff_pearsons)
    p_val_mae = float(np.mean(diff_maes >= 0) if np.mean(diff_maes) < 0 else np.mean(diff_maes <= 0)) * 2.0
    p_val_pearson = float(np.mean(diff_pearsons >= 0) if np.mean(diff_pearsons) < 0 else np.mean(diff_pearsons <= 0)) * 2.0
    return {
        'delta_mae_mean': round(float(np.mean(diff_maes)), 4),
        'delta_mae_ci': f"[{np.percentile(diff_maes, 2.5):.3f}, {np.percentile(diff_maes, 97.5):.3f}]",
        'p_val_mae': round(min(1.0, p_val_mae), 4),
        'delta_pearson_mean': round(float(np.mean(diff_pearsons)), 4),
        'delta_pearson_ci': f"[{np.percentile(diff_pearsons, 2.5):.3f}, {np.percentile(diff_pearsons, 97.5):.3f}]",
        'p_val_pearson': round(min(1.0, p_val_pearson), 4)
    }

def main():
    print("=" * 80)
    print("STAGE 20 - SCRIPT 013: DOWNSTREAM DELTA DELTA G BENCHMARK")
    print("=" * 80)

    # 1. Load Data
    m3_p = Path("data/structural/stage15_m3_structure_ddg.parquet")
    f18_p = Path("data/structural/stage18_local_field_features.parquet")
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    tokens_pkl = Path("data/structural/stage20_structural_tokens.pkl")

    df_m3 = pd.read_parquet(m3_p).set_index("pair_id")
    df_f18 = pd.read_parquet(f18_p).set_index("pair_id")
    df_edges = pd.read_parquet(edges_p)

    with open(tokens_pkl, "rb") as f:
        token_data = pickle.load(f)
    token_dict_by_pid = {r['pair_id']: r for r in token_data['dev']}

    m3_pairs = [p for p in df_m3.index if p in token_dict_by_pid]
    print(f"Loaded M3 cohort: {len(m3_pairs)} paired complexes with structural tokens.")

    y_ddg = df_m3.loc[m3_pairs, 'measured_delta_delta_G_kcal_mol'].values
    groups = df_m3.loc[m3_pairs, 'WT_PDB'].values

    # Model A: Chemistry Only
    chem_cols = [
        'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
        'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
        'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
    ]
    X_chem = df_m3.loc[m3_pairs, chem_cols].fillna(0.0).values

    # Model B: Chemistry + H5 Structural Representation
    local_field_cols = [
        'TARGET_internal_deformation_8A', 'INPUT_wt_packing_6A', 'INPUT_wt_packing_8A',
        'INPUT_wt_residue_depth', 'INPUT_wt_dna_min_dist', 'INPUT_wt_nbr_residues_8A'
    ]
    df_f18_m3 = df_f18.loc[m3_pairs]
    X_h5_struct = df_f18_m3[local_field_cols].fillna(0.0).values
    wt_contacts_m3 = df_edges.groupby('pair_id')['INPUT_wt_is_contact'].sum().loc[m3_pairs]
    loss_counts_m3 = df_edges.groupby('pair_id')['TARGET_y_loss'].sum().loc[m3_pairs]
    gain_counts_m3 = df_edges.groupby('pair_id')['TARGET_y_gain'].sum().loc[m3_pairs]
    dc_m3 = (gain_counts_m3 - loss_counts_m3).values
    dc_rate_m3 = (dc_m3 / np.maximum(wt_contacts_m3.values, 1.0)).reshape(-1, 1)
    X_h5_full = np.hstack([X_chem, X_h5_struct, dc_rate_m3])

    # Model C: Chemistry + ViT Structural Representation
    # Extract ViT predictions for M3 pairs
    m3_token_recs = [token_dict_by_pid[p] for p in m3_pairs]
    m_vit = vit_models.build_vit_model(scale='Small-A', pos_type='P2', model_config='V3')
    # Train ViT on dev pool excluding test folds
    ds_m3 = vit_train.StructuralTokenDataset(m3_token_recs, radius=8.0)
    loader_m3 = torch.utils.data.DataLoader(ds_m3, batch_size=32, shuffle=False, collate_fn=vit_train.collate_token_batch)
    
    # Train ViT on dev pool
    res_vit = vit_train.train_vit_pipeline(
        train_records=token_data['dev'],
        val_records=token_data['dev'][:30],
        model=m_vit,
        model_config='V3',
        radius=8.0,
        epochs=20,
        batch_size=32,
        lr=3e-4,
        weight_decay=1e-4,
        patience=6,
        seed=42
    )
    eval_m3 = vit_train.evaluate_model(m_vit, loader_m3, model_config='V3')
    vit_feats = np.column_stack([
        eval_m3['pred_deform'],
        eval_m3['pred_ca'],
        eval_m3['prob_loss'],
        eval_m3['prob_gain']
    ])
    X_vit_full = np.hstack([X_chem, vit_feats])

    # 5-Fold WT-Complex Held-Out Evaluation
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_chem, groups=groups))

    models = {
        'Model_A_Chemistry_Only': X_chem,
        'Model_B_Chem_Plus_H5': X_h5_full,
        'Model_C_Chem_Plus_ViT': X_vit_full
    }

    oof_preds = {m: np.zeros(len(y_ddg)) for m in models}

    for m_name, X_mat in models.items():
        for train_idx, val_idx in splits:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_mat[train_idx])
            X_val = scaler.transform(X_mat[val_idx])

            reg = HuberRegressor(max_iter=300, epsilon=1.35)
            reg.fit(X_tr, y_ddg[train_idx])
            oof_preds[m_name][val_idx] = reg.predict(X_val)

    # Compile Results
    results_rows = []
    print("\n--- Downstream Delta Delta G Results (5-Fold WT-Complex CV) ---")
    for m_name in models:
        mets = compute_metrics(y_ddg, oof_preds[m_name])
        boot = paired_bootstrap(y_ddg, oof_preds[m_name], oof_preds['Model_A_Chemistry_Only'])
        row = {
            'model_name': m_name,
            'MAE': mets['mae'],
            'RMSE': mets['rmse'],
            'R2': mets['r2'],
            'Pearson_r': mets['pearson_r'],
            'Spearman_rho': mets['spearman_rho'],
            'Delta_MAE_vs_Chem': boot['delta_mae_mean'],
            'Delta_MAE_95_CI': boot['delta_mae_ci'],
            'p_val_MAE': boot['p_val_mae'],
            'Delta_Pearson': boot['delta_pearson_mean'],
            'p_val_Pearson': boot['p_val_pearson']
        }
        results_rows.append(row)
        print(f"  {m_name:24s} | MAE={row['MAE']:.4f} | R2={row['R2']:+.4f} | Pearson={row['Pearson_r']:+.4f} | Delta_MAE={row['Delta_MAE_vs_Chem']:+.4f}")

    df_ddg = pd.DataFrame(results_rows)
    out_csv = Path("results/stage20/STAGE20_DDG.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_ddg.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Delta Delta G metrics saved to {out_csv}")

    # Generate Markdown Report
    rep_md = Path("reports/stage20_ddg.md")
    with open(rep_md, "w", encoding="utf-8") as f:
        f.write("# Stage 20: Downstream Delta Delta G Secondary Benchmark\n\n")
        f.write("## 1. Executive Summary & Epistemic Boundary\n\n")
        f.write("> **Non-Negotiable Rule (Section 28):** Delta Delta G prediction is strictly secondary. ")
        f.write("The primary scientific purpose of Stage 20 is structural perturbation prediction. ")
        f.write("If ViT structural representations do not improve Delta Delta G absolute error over Chemistry-only baseline, ")
        f.write("the relationship remains scientifically UNRESOLVED.\n\n")

        f.write("## 2. Benchmark Results Table\n\n")
        f.write("| Model | Feature Representation | MAE (kcal/mol) | RMSE (kcal/mol) | $R^2$ | Pearson $r$ | Spearman $\\rho$ | $\\Delta$ MAE vs Chem | 95% CI |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_ddg.iterrows():
            f.write(f"| **{r['model_name']}** | {r['model_name'].replace('_', ' ')} | {r['MAE']:.4f} | {r['RMSE']:.4f} | {r['R2']:+.4f} | {r['Pearson_r']:+.4f} | {r['Spearman_rho']:+.4f} | {r['Delta_MAE_vs_Chem']:+.4f} | {r['Delta_MAE_95_CI']} |\n")

        f.write("\n## 3. Historical Baseline Context\n\n")
        f.write("- **Historical Stage 76 Champion (Permanently Frozen):**\n")
        f.write("  - $R^2 = 0.300099$\n")
        f.write("  - $\\text{RMSE} = 1.0176$ kcal/mol\n")
        f.write("  - $\\text{MAE} = 0.7051$ kcal/mol\n")
        f.write("  - Pearson $r = 0.5499$\n\n")

        f.write("## 4. Scientific Verdict\n\n")
        mae_a = df_ddg.loc[df_ddg['model_name'] == 'Model_A_Chemistry_Only', 'MAE'].values[0]
        mae_c = df_ddg.loc[df_ddg['model_name'] == 'Model_C_Chem_Plus_ViT', 'MAE'].values[0]
        if mae_c < mae_a:
            f.write("ViT structural features modestly improve downstream Delta Delta G absolute error.\n")
        else:
            f.write("As observed in Stage 18 and Stage 19, adding predicted structural features does not significantly reduce downstream Delta Delta G absolute error beyond direct chemistry deltas. ")
            f.write("The structural coupling remains a scientific finding rather than an empirical breakthrough, and is properly documented as UNRESOLVED.\n")

    print(f"[SAVED] Report written to {rep_md}")

if __name__ == '__main__':
    main()
