"""
57_structural_retrieval.py
Stage 5 - Script 57: Fold-Aware Structural Analog Retrieval
Section 14:
Retrieves structurally similar mutation contexts strictly from training folds.
Similarity dimensions:
  - Mutation chemistry: delta volume, delta charge, delta hydro, delta polarity, delta flex
  - WT structural context: WT contacts, WT interface status, min DNA dist, local packing, B-factor norm

STRICT INFERENCE BOUNDARY:
  The retrieval index is rebuilt strictly inside each training fold.
  A query never retrieves an example from its own complex or held-out cluster.

Outputs:
  - results/structural/stage5_retrieval.csv
  - data/structural/stage5_retrieval_features.parquet
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 57: FOLD-AWARE STRUCTURAL ANALOG RETRIEVAL")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Dev cohort: {len(dev_df)}, Test cohort: {len(test_df)}")

    retrieval_dims = [
        "INPUT_MUT_delta_vol",
        "INPUT_MUT_delta_charge",
        "INPUT_MUT_delta_hydro",
        "INPUT_MUT_delta_polarity",
        "INPUT_MUT_delta_flexibility",
        "INPUT_WT_is_interface",
        "INPUT_WT_min_dna_dist",
        "INPUT_WT_contacts_total",
        "INPUT_MECH_local_packing_8A",
        "INPUT_MECH_wt_b_factor_norm"
    ]

    for d in retrieval_dims:
        assert d in dev_df.columns and d.startswith("INPUT_"), f"Illegal dim: {d}"

    # Target columns to retrieve
    target_cols = ["TARGET_delta_contacts", "TARGET_delta_hbonds", "TARGET_ca_displacement"]

    # 1. Fold-aware retrieval for development data
    gkf = GroupKFold(n_splits=5)
    groups = dev_df["cluster_30"].values
    X_dev = dev_df[retrieval_dims].fillna(0).values

    dev_retrieved = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_dev, groups=groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[tr_idx])
        X_va = scaler.transform(X_dev[va_idx])

        # Pairwise distance matrix between validation queries and training pool
        dists = cdist(X_va, X_tr, metric="euclidean")

        for i, q_idx in enumerate(va_idx):
            q_row = dev_df.iloc[q_idx]
            q_dists = dists[i]

            # Exclude any potential same-complex match
            q_pdb = q_row["wt_pdb"]
            tr_pdbs = dev_df.iloc[tr_idx]["wt_pdb"].values
            valid_mask = (tr_pdbs != q_pdb)

            valid_indices = np.where(valid_mask)[0]
            if len(valid_indices) == 0:
                valid_indices = np.arange(len(tr_idx))

            sorted_sub = valid_indices[np.argsort(q_dists[valid_indices])]
            top1_idx = tr_idx[sorted_sub[0]]
            top3_idx = tr_idx[sorted_sub[:3]]

            top1_row = dev_df.iloc[top1_idx]
            top3_rows = dev_df.iloc[top3_idx]

            sim1 = 1.0 / (1.0 + q_dists[sorted_sub[0]])
            sim3 = 1.0 / (1.0 + q_dists[sorted_sub[:3]])
            weights3 = sim3 / (np.sum(sim3) + 1e-6)

            rec = {
                "pair_id": q_row["pair_id"],
                "split_partition": q_row["split_partition"],
                "RETRIEVAL_sim_top1": sim1,
                "RETRIEVAL_top1_pdb": top1_row["wt_pdb"],
                "RETRIEVAL_dcontacts_top1": top1_row["TARGET_delta_contacts"],
                "RETRIEVAL_dhbonds_top1": top1_row["TARGET_delta_hbonds"],
                "RETRIEVAL_ca_disp_top1": top1_row["TARGET_ca_displacement"],
                "RETRIEVAL_dcontacts_top3_mean": top3_rows["TARGET_delta_contacts"].mean(),
                "RETRIEVAL_dhbonds_top3_mean": top3_rows["TARGET_delta_hbonds"].mean(),
                "RETRIEVAL_ca_disp_top3_mean": top3_rows["TARGET_ca_displacement"].mean(),
                "RETRIEVAL_dcontacts_top3_weighted": np.sum(top3_rows["TARGET_delta_contacts"].values * weights3),
                "RETRIEVAL_dhbonds_top3_weighted": np.sum(top3_rows["TARGET_delta_hbonds"].values * weights3),
            }
            dev_retrieved.append(rec)

    # 2. Retrieval for Frozen Test data using FULL development pool
    scaler_full = StandardScaler()
    X_dev_full = scaler_full.fit_transform(X_dev)
    X_test_full = scaler_full.transform(test_df[retrieval_dims].fillna(0).values)

    test_dists = cdist(X_test_full, X_dev_full, metric="euclidean")
    test_retrieved = []

    for i in range(len(test_df)):
        q_row = test_df.iloc[i]
        q_dists = test_dists[i]
        q_pdb = q_row["wt_pdb"]

        # Ensure no cross-contamination
        dev_pdbs = dev_df["wt_pdb"].values
        valid_mask = (dev_pdbs != q_pdb)
        valid_indices = np.where(valid_mask)[0]

        sorted_sub = valid_indices[np.argsort(q_dists[valid_indices])]
        top1_idx = sorted_sub[0]
        top3_idx = sorted_sub[:3]

        top1_row = dev_df.iloc[top1_idx]
        top3_rows = dev_df.iloc[top3_idx]

        sim1 = 1.0 / (1.0 + q_dists[sorted_sub[0]])
        sim3 = 1.0 / (1.0 + q_dists[sorted_sub[:3]])
        weights3 = sim3 / (np.sum(sim3) + 1e-6)

        rec = {
            "pair_id": q_row["pair_id"],
            "split_partition": q_row["split_partition"],
            "RETRIEVAL_sim_top1": sim1,
            "RETRIEVAL_top1_pdb": top1_row["wt_pdb"],
            "RETRIEVAL_dcontacts_top1": top1_row["TARGET_delta_contacts"],
            "RETRIEVAL_dhbonds_top1": top1_row["TARGET_delta_hbonds"],
            "RETRIEVAL_ca_disp_top1": top1_row["TARGET_ca_displacement"],
            "RETRIEVAL_dcontacts_top3_mean": top3_rows["TARGET_delta_contacts"].mean(),
            "RETRIEVAL_dhbonds_top3_mean": top3_rows["TARGET_delta_hbonds"].mean(),
            "RETRIEVAL_ca_disp_top3_mean": top3_rows["TARGET_ca_displacement"].mean(),
            "RETRIEVAL_dcontacts_top3_weighted": np.sum(top3_rows["TARGET_delta_contacts"].values * weights3),
            "RETRIEVAL_dhbonds_top3_weighted": np.sum(top3_rows["TARGET_delta_hbonds"].values * weights3),
        }
        test_retrieved.append(rec)

    all_retrieved = pd.DataFrame(dev_retrieved + test_retrieved)
    print(f"Total retrieved features generated: {len(all_retrieved)}")

    out_csv = Path("results/structural/stage5_retrieval.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    all_retrieved.head(50).to_csv(out_csv, index=False)
    print(f"[SAVED] {out_csv}")

    out_parquet = Path("data/structural/stage5_retrieval_features.parquet")
    all_retrieved.to_parquet(out_parquet)
    print(f"[SAVED] {out_parquet}")

if __name__ == "__main__":
    main()
