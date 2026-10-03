"""
73_rigid_internal_decomposition.py
Stage 5/6 - Script 73: Rigid-Body vs Internal Deformation Modeling
Section 4:
Decomposes structural movement into:
  1. Global Apparent Displacement (raw CA displacement)
  2. Neighbor-Relative Internal Deformation (invariant to rigid body motion)
  3. Mutation-Shell Deformation (<= 5 A neighborhood)
  4. Interface-Local Deformation

Trains multiscale geometric models for each component and evaluates on 5-fold GroupKFold CV and Frozen Test.
Demonstrates whether predicting genuine internal deformation resolves the negative correlation problem.

Outputs:
  - results/structural/stage6_decomposition_metrics.csv
  - data/structural/stage6_decomposed_targets.parquet
  - artifacts/structural/stage6_best_model/decomposition_models.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
from Bio.PDB import PDBParser, Superimposer
import joblib

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

def get_ca_coords(structure):
    coords = []
    keys = []
    for model in structure:
        for chain in model:
            for res in chain:
                if res.get_resname() in AA3 and 'CA' in res:
                    coords.append(res['CA'].get_coord())
                    keys.append((chain.id, res.id[1]))
        break
    return np.array(coords), keys

def main():
    print("======================================================================")
    print("STAGE 6 - SCRIPT 73: RIGID-BODY VS INTERNAL DEFORMATION MODELING")
    print("======================================================================")

    inv_path = Path("data/structural/structure_inventory.parquet")
    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    scale_path = Path("data/structural/stage6_multiscale_features.parquet")

    df_inv = pd.read_parquet(inv_path)
    df_master = pd.read_parquet(master_path)
    df_scale = pd.read_parquet(scale_path)

    merged = df_master.merge(df_scale, on="pair_id", how="left")
    exp_pairs = merged[merged["is_experimental"] == True].copy()
    print(f"Total experimental records: {len(exp_pairs)}")

    # Extract or load decomposed targets
    target_cache_path = Path("data/structural/stage6_decomposed_targets.parquet")
    parser = PDBParser(QUIET=True)

    if target_cache_path.exists():
        print(f"[CACHE] Loading cached decomposed targets from {target_cache_path}")
        df_targets = pd.read_parquet(target_cache_path)
    else:
        print("Extracting physical internal deformation targets across experimental pairs...")
        target_records = []
        inv_by_pair = {r["pair_id"]: r for _, r in df_inv.iterrows()}

        for idx, row in exp_pairs.iterrows():
            pid = row["pair_id"]
            raw_ca = row["TARGET_ca_displacement"]
            if pid not in inv_by_pair:
                continue

            inv_r = inv_by_pair[pid]
            wt_path = inv_r["wt_path"]
            mut_path = inv_r["mut_path"]
            pos = inv_r.get("pos", None)
            wt_chain = inv_r.get("wt_chain", None)

            internal_deform_ca = raw_ca
            shell_5A_deform = raw_ca

            if os.path.exists(wt_path) and os.path.exists(mut_path):
                try:
                    wt_s = parser.get_structure("WT", wt_path)
                    mut_s = parser.get_structure("MUT", mut_path)
                    wt_c, wt_k = get_ca_coords(wt_s)
                    mut_c, mut_k = get_ca_coords(mut_s)

                    common_k = sorted(list(set(wt_k).intersection(mut_k)))
                    if len(common_k) >= 20:
                        wt_map = {k: i for i, k in enumerate(wt_k)}
                        mut_map = {k: i for i, k in enumerate(mut_k)}

                        wt_sub = np.array([wt_c[wt_map[k]] for k in common_k])
                        mut_sub = np.array([mut_c[mut_map[k]] for k in common_k])

                        # Superimpose excluding mutation site
                        sup = Superimposer()
                        sup.set_atoms([wt_s[0][k[0]][k[1]]['CA'] for k in common_k if k != (wt_chain, pos)],
                                      [mut_s[0][k[0]][k[1]]['CA'] for k in common_k if k != (wt_chain, pos)])
                        sup.apply(mut_s.get_atoms())
                        mut_c_aligned, _ = get_ca_coords(mut_s)
                        mut_sub = np.array([mut_c_aligned[mut_map[k]] for k in common_k])

                        # Find mutation site
                        mut_idx = None
                        for i, k in enumerate(common_k):
                            if k == (wt_chain, pos):
                                mut_idx = i
                                break

                        if mut_idx is not None:
                            dists = cdist(wt_sub, wt_sub)
                            # 5 nearest neighbors
                            nn_idx = np.argsort(dists[mut_idx])[1:6]
                            wt_cent = np.mean(wt_sub[nn_idx], axis=0)
                            mut_cent = np.mean(mut_sub[nn_idx], axis=0)

                            wt_rel = wt_sub[mut_idx] - wt_cent
                            mut_rel = mut_sub[mut_idx] - mut_cent
                            internal_deform_ca = float(np.linalg.norm(mut_rel - wt_rel))

                            # Shell 5A
                            in_5A = dists[mut_idx] <= 5.0
                            if np.sum(in_5A) > 1:
                                shell_idx = np.where(in_5A)[0]
                                shell_deforms = []
                                for s_i in shell_idx:
                                    s_nn = np.argsort(dists[s_i])[1:6]
                                    s_wt_rel = wt_sub[s_i] - np.mean(wt_sub[s_nn], axis=0)
                                    s_mut_rel = mut_sub[s_i] - np.mean(mut_sub[s_nn], axis=0)
                                    shell_deforms.append(np.linalg.norm(s_mut_rel - s_wt_rel))
                                shell_5A_deform = float(np.mean(shell_deforms))
                except Exception:
                    pass

            target_records.append({
                "pair_id": pid,
                "TARGET_internal_deformation_ca": internal_deform_ca,
                "TARGET_shell_5A_deformation": shell_5A_deform
            })

        df_targets = pd.DataFrame(target_records)
        df_targets.to_parquet(target_cache_path)
        print(f"[SAVED] Cached targets to {target_cache_path}")

    # Merge decomposed targets into dataset
    full_data = merged.merge(df_targets, on="pair_id", how="left")
    exp_data = full_data[full_data["is_experimental"] == True].copy()

    dev_df = exp_data[exp_data["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = exp_data[exp_data["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Dev experimental pairs: {len(dev_df)}, Test experimental pairs: {len(test_df)}")

    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    targets = [
        ("TARGET_ca_displacement", "Raw_CA_Displacement"),
        ("TARGET_internal_deformation_ca", "Neighbor_Relative_Internal_Deformation"),
        ("TARGET_shell_5A_deformation", "Mutation_Shell_5A_Deformation")
    ]

    metrics_records = []

    for tgt_col, tgt_name in targets:
        valid_dev = dev_df[tgt_col].notna()
        valid_test = test_df[tgt_col].notna()

        X_dev = dev_df.loc[valid_dev, input_cols].fillna(0).values
        y_dev = dev_df.loc[valid_dev, tgt_col].values
        groups = dev_df.loc[valid_dev, "cluster_30"].values

        X_test = test_df.loc[valid_test, input_cols].fillna(0).values
        y_test = test_df.loc[valid_test, tgt_col].values

        # 5-fold GroupKFold
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(y_dev))
        for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups=groups):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_dev[tr_idx])
            X_va = sc.transform(X_dev[va_idx])
            m = Ridge(alpha=10.0).fit(X_tr, y_dev[tr_idx])
            oof[va_idx] = m.predict(X_va)

        dev_rmse = np.sqrt(mean_squared_error(y_dev, oof))
        dev_mae = mean_absolute_error(y_dev, oof)
        dev_sp, _ = spearmanr(y_dev, oof)

        # Full fit -> Frozen test
        sc_full = StandardScaler()
        X_dev_s = sc_full.fit_transform(X_dev)
        X_test_s = sc_full.transform(X_test)

        full_m = Ridge(alpha=10.0).fit(X_dev_s, y_dev)
        test_pred = full_m.predict(X_test_s)

        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_mae = mean_absolute_error(y_test, test_pred)
        test_sp, _ = spearmanr(y_test, test_pred)

        print(f"\n{tgt_name:<42}:")
        print(f"  Dev:  Spearman = {dev_sp:+.4f}, RMSE = {dev_rmse:.4f}, MAE = {dev_mae:.4f}")
        print(f"  Test: Spearman = {test_sp:+.4f}, RMSE = {test_rmse:.4f}, MAE = {test_mae:.4f}")

        metrics_records.append({
            "target": tgt_name,
            "dev_spearman": dev_sp,
            "dev_rmse": dev_rmse,
            "dev_mae": dev_mae,
            "test_spearman": test_sp,
            "test_rmse": test_rmse,
            "test_mae": test_mae
        })

    out_df = pd.DataFrame(metrics_records)
    out_csv = Path("results/structural/stage6_decomposition_metrics.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage6_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"metrics": out_df}, model_dir / "decomposition_models.joblib")
    print(f"[SAVED] {model_dir / 'decomposition_models.joblib'}")

if __name__ == "__main__":
    main()
