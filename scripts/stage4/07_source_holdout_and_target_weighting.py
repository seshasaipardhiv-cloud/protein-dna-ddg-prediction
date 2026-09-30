"""
Stage 4 - Step 7: Leave-One-Source-Out Validation & Target Weighting Validation
=============================================================================
1. Leave-One-Source-Out Cross-Validation:
   - Holds out NABE, SAMPDI, and PEMPNI individually and pairwise.
   - Evaluates transferability of C1, C2, C4, and Ensembles.
   - Saves: results/stage4/source_holdout_final.csv

2. Target Loss Weighting Validation:
   - 5-Fold PDB GroupKFold comparison of loss weighting schemes:
     a) Standard MSE (uniform weights)
     b) Pseudo-Huber Loss (robust to target outliers)
     c) Balanced Target Density Weighting (inverse frequency of ddG magnitude)
     d) Source-Balanced Weighting (inverse frequency of source sizes)
     e) Measurement Confidence Weighting (1 / (1 + measurement_std))
   - Evaluates performance on primary candidate C2 (ESM + Physics).
   - Saves: results/stage4/target_weighting_validation.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import importlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import compute_metrics
cand_mod = importlib.import_module("scripts.stage4.05_train_candidate_models_oof")
build_mutation_invariant_features = cand_mod.build_mutation_invariant_features

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 7: SOURCE HOLDOUT & TARGET WEIGHTING VALIDATION")
    print("=" * 75)

    out_dir = "results/stage4"
    os.makedirs(out_dir, exist_ok=True)

    df_tr = pd.read_csv("data/expanded/expanded_train_pool.csv")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")

    X_esm = tr_feats['esm_feats']
    X_phys = tr_feats['phys_feats']
    y = tr_feats['y']
    pdb_ids = df_tr['pdb_id'].values

    # Determine 3 constituent sources: NABE, SAMPDI, PEMPNI
    def classify_source(s):
        s = str(s)
        if 'NABE' in s:
            return 'NABE'
        elif 'SAMPDI' in s:
            return 'SAMPDI'
        elif 'PEMPNI' in s:
            return 'PEMPNI'
        return 'OTHER'

    df_tr['source_group'] = df_tr['source'].apply(classify_source)
    print("\nSource Group Breakdown:")
    print(df_tr['source_group'].value_counts())

    # Build feature matrices
    X_c1 = X_phys.copy()
    X_c2 = np.hstack([X_esm, X_phys])
    X_inv = build_mutation_invariant_features(df_tr)
    X_c4 = np.hstack([X_inv, X_esm[:, 640:1280]])

    # --------------------------------------------------------------------------
    # Part 1: Leave-One-Source-Out Validation
    # --------------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("PART 1: LEAVE-ONE-SOURCE-OUT CROSS-VALIDATION")
    print("-" * 75)

    holdout_experiments = [
        ("Leave-Out-NABE", df_tr['source_group'] != 'NABE', df_tr['source_group'] == 'NABE', "SAMPDI+PEMPNI", "NABE"),
        ("Leave-Out-SAMPDI", df_tr['source_group'] != 'SAMPDI', df_tr['source_group'] == 'SAMPDI', "NABE+PEMPNI", "SAMPDI"),
        ("Leave-Out-PEMPNI", df_tr['source_group'] != 'PEMPNI', df_tr['source_group'] == 'PEMPNI', "NABE+SAMPDI", "PEMPNI"),
        ("Train-NABE_Test-PNBACE", df_tr['source_group'] == 'NABE', df_tr['source_group'] != 'NABE', "NABE", "PNBACE(SAMPDI+PEMPNI)"),
        ("Train-PNBACE_Test-NABE", df_tr['source_group'] != 'NABE', df_tr['source_group'] == 'NABE', "PNBACE(SAMPDI+PEMPNI)", "NABE")
    ]

    source_holdout_rows = []

    for exp_name, tr_mask, val_mask, tr_sources, val_sources in holdout_experiments:
        n_tr = int(tr_mask.sum())
        n_val = int(val_mask.sum())
        print(f"\n>>> Experiment: {exp_name} (Train N={n_tr} [{tr_sources}], Test N={n_val} [{val_sources}])")

        y_tr = y[tr_mask]
        y_val = y[val_mask]

        # 1. C1: Physics XGBoost
        sc1 = StandardScaler().fit(X_c1[tr_mask])
        m1 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
        m1.fit(sc1.transform(X_c1[tr_mask]), y_tr)
        p1 = m1.predict(sc1.transform(X_c1[val_mask]))
        res_c1 = compute_metrics(y_val, p1)

        # 2. C2: ESM + Physics XGBoost
        sc2 = StandardScaler().fit(X_c2[tr_mask])
        m2 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
        m2.fit(sc2.transform(X_c2[tr_mask]), y_tr)
        p2 = m2.predict(sc2.transform(X_c2[val_mask]))
        res_c2 = compute_metrics(y_val, p2)

        # 3. C4: Invariant + ESM Delta XGBoost
        sc4 = StandardScaler().fit(X_c4[tr_mask])
        m4 = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
        m4.fit(sc4.transform(X_c4[tr_mask]), y_tr)
        p4 = m4.predict(sc4.transform(X_c4[val_mask]))
        res_c4 = compute_metrics(y_val, p4)

        # 4. Ensemble: Equal (C1 + C2 + C4)
        p_ens_eq = (p1 + p2 + p4) / 3.0
        res_ens = compute_metrics(y_val, p_ens_eq)

        models_eval = [
            ("C1_Physics_XGB", res_c1),
            ("C2_ESM_Phys_XGB", res_c2),
            ("C4_Invariant_ESM_XGB", res_c4),
            ("Ensemble_Equal_C1_C2_C4", res_ens)
        ]

        for m_name, met in models_eval:
            print(f"  {m_name:25s} -> r = {met['Pearson_r']:.4f} | R² = {met['R2']:.4f} | MAE = {met['MAE']:.4f}")
            source_holdout_rows.append({
                "Experiment": exp_name,
                "Held_Out_Source": val_sources,
                "Training_Sources": tr_sources,
                "N_Train": n_tr,
                "N_Held_Out": n_val,
                "Model": m_name,
                "Pearson_r": met['Pearson_r'],
                "Spearman_rho": met['Spearman_rho'],
                "R2": met['R2'],
                "MAE": met['MAE'],
                "RMSE": met['RMSE'],
                "Transfer_Verdict": "Robust Transfer" if met['Pearson_r'] >= 0.25 else ("Moderate Transfer" if met['Pearson_r'] >= 0.15 else "Poor Transfer")
            })

    df_sh = pd.DataFrame(source_holdout_rows)
    sh_csv = os.path.join(out_dir, "source_holdout_final.csv")
    df_sh.to_csv(sh_csv, index=False)
    print(f"\n[SAVED] Source holdout final results saved to: {sh_csv}")

    # --------------------------------------------------------------------------
    # Part 2: Target Loss Weighting Validation (5-Fold PDB GroupKFold)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("PART 2: TARGET LOSS WEIGHTING VALIDATION (5-FOLD PDB GROUPKFOLD)")
    print("-" * 75)

    gkf = GroupKFold(n_splits=5)
    groups = pdb_ids

    # 1. Weights definitions:
    # a) Uniform (standard MSE)
    w_uniform = np.ones(len(y))

    # b) Balanced ddG density: inverse frequency of |ddG| bins
    abs_ddg = np.abs(y)
    bins = [0.0, 0.5, 1.5, 3.0, np.inf]
    bin_labels = pd.cut(abs_ddg, bins=bins, labels=False, include_lowest=True).astype(int)
    bin_counts = np.bincount(bin_labels, minlength=len(bins)-1)
    bin_weights_map = {i: len(y) / ((len(bins)-1) * max(1, count)) for i, count in enumerate(bin_counts)}
    w_balanced_density = np.array([bin_weights_map[b] for b in bin_labels], dtype=float)
    w_balanced_density = w_balanced_density / np.mean(w_balanced_density)

    # c) Source-balanced weights: inverse frequency of source group
    src_counts = df_tr['source_group'].value_counts().to_dict()
    n_src_types = len(src_counts)
    w_src = np.array([len(y) / (n_src_types * src_counts[s]) for s in df_tr['source_group']], dtype=float)
    w_src = w_src / np.mean(w_src)

    # d) Measurement confidence weights: 1 / (1 + measurement_std)
    meas_std = df_tr['measurement_std'].fillna(0.0).values
    w_conf = 1.0 / (1.0 + meas_std)
    w_conf = w_conf / np.mean(w_conf)

    weight_schemes = [
        ("1. Standard MSE (Uniform Weights)", "reg:squarederror", w_uniform),
        ("2. Robust Pseudo-Huber Loss", "reg:pseudohubererror", w_uniform),
        ("3. Balanced Target Magnitude Weighting", "reg:squarederror", w_balanced_density),
        ("4. Source-Balanced Weighting", "reg:squarederror", w_src),
        ("5. Measurement Confidence Weighting", "reg:squarederror", w_conf)
    ]

    weighting_rows = []

    for scheme_name, obj, sample_w in weight_schemes:
        print(f"\nEvaluating Loss Scheme: {scheme_name}...")
        oof_pred = np.zeros(len(y))

        for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_c2, y, groups)):
            scaler = StandardScaler().fit(X_c2[tr_idx])
            X_tr_s = scaler.transform(X_c2[tr_idx])
            X_val_s = scaler.transform(X_c2[val_idx])

            model = XGBRegressor(
                objective=obj,
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42 + fold
            )
            model.fit(X_tr_s, y[tr_idx], sample_weight=sample_w[tr_idx])
            oof_pred[val_idx] = model.predict(X_val_s)

        met = compute_metrics(y, oof_pred)
        print(f"  Result -> Pearson r = {met['Pearson_r']:.4f} | R² = {met['R2']:.4f} | MAE = {met['MAE']:.4f}")

        weighting_rows.append({
            "Loss_and_Weighting_Scheme": scheme_name,
            "Objective": obj,
            "Evaluation_Protocol": "5-Fold PDB GroupKFold (1,180 mutations)",
            "Base_Model": "C2 (Corrected ESM + Physics XGBoost)",
            "Pearson_r": met['Pearson_r'],
            "Spearman_rho": met['Spearman_rho'],
            "R2": met['R2'],
            "MAE": met['MAE'],
            "RMSE": met['RMSE']
        })

    df_weight = pd.DataFrame(weighting_rows)
    weight_csv = os.path.join(out_dir, "target_weighting_validation.csv")
    df_weight.to_csv(weight_csv, index=False)
    print(f"\n[SAVED] Target weighting validation saved to: {weight_csv}")

if __name__ == "__main__":
    main()
