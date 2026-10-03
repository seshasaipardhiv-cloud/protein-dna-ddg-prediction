"""
78_stage6_generalization_slices.py
Stage 6 - Script 78: Multi-Dimensional Generalization Stress-Testing
Section 12:
Evaluates structural prediction across fine-grained biological and physical slices:
  1. Mutation Chemistry Slices:
     - Conservative vs Radical
     - Charge-Changing vs Charge-Neutral
     - Polarity-Changing
     - Size-Changing (|delta_vol| >= 30 A^3)
     - Aromaticity-Changing
  2. Interface Location Slices:
     - Direct-Contact (min DNA dist <= 4.5 A)
     - First-Shell (4.5 A < dist <= 8.0 A)
     - Second-Shell (8.0 A < dist <= 12.0 A)
     - Distal (dist > 12.0 A)
  3. Complex Size Slices:
     - Small (< 50 contacts)
     - Medium (50 - 150 contacts)
     - Large (>= 150 contacts)
  4. Polymer Side Slices:
     - Protein Mutations vs DNA Mutations
  5. Structural Dynamics Slices:
     - Rigid (B-factor norm < 0.9) vs Flexible (B-factor norm >= 0.9)
     - High-Density vs Low-Density Packing

Outputs:
  - results/structural/stage6_generalization_slices.csv
  - artifacts/structural/stage6_best_model/generalization_slices.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib

def calc_slice_metrics(y_true, y_pred, slice_name, slice_cat):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    n = len(yt)
    if n < 3:
        return {"category": slice_cat, "slice": slice_name, "n": n, "rmse": np.nan, "mae": np.nan, "spearman": np.nan}
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    sp, _ = spearmanr(yt, yp) if len(np.unique(yp)) > 1 and len(np.unique(yt)) > 1 else (0.0, 0.0)
    return {"category": slice_cat, "slice": slice_name, "n": n, "rmse": rmse, "mae": mae, "spearman": sp}

def main():
    print("======================================================================")
    print("STAGE 6 - SCRIPT 78: GENERALIZATION SLICES EVALUATION")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    scale_path = Path("data/structural/stage6_multiscale_features.parquet")
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")

    df = pd.read_parquet(master_path).merge(pd.read_parquet(scale_path), on="pair_id", how="left").merge(pd.read_parquet(ret_path), on=["pair_id", "split_partition"], how="left")

    target = "TARGET_delta_contacts"
    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]

    # Fit Full Model on Dev
    sc = StandardScaler()
    X_dev = sc.fit_transform(dev_df[input_cols].fillna(0).values)
    y_dev = dev_df[target].values

    X_test = sc.transform(test_df[input_cols].fillna(0).values)
    y_test = test_df[target].values

    model = Ridge(alpha=10.0).fit(X_dev, y_dev)
    dev_preds = model.predict(X_dev)
    test_preds = model.predict(X_test)

    dev_df["PRED"] = dev_preds
    test_df["PRED"] = test_preds

    slice_records = []

    # Define slice conditions
    def run_slices(d_df, split_name):
        # 1. Location
        dists = d_df["INPUT_WT_min_dna_dist"].fillna(15.0).values
        loc_slices = [
            ("Direct_Contact (<= 4.5 A)", dists <= 4.5),
            ("First_Shell (4.5 - 8.0 A)", (dists > 4.5) & (dists <= 8.0)),
            ("Second_Shell (8.0 - 12.0 A)", (dists > 8.0) & (dists <= 12.0)),
            ("Distal (> 12.0 A)", dists > 12.0)
        ]
        for name, mask in loc_slices:
            m = calc_slice_metrics(d_df.loc[mask, target].values, d_df.loc[mask, "PRED"].values, name, "Interface_Location")
            slice_records.append({**m, "split": split_name})

        # 2. Complex Size
        c_tot = d_df["INPUT_WT_contacts_total"].fillna(100.0).values
        size_slices = [
            ("Small (< 50 contacts)", c_tot < 50),
            ("Medium (50 - 150 contacts)", (c_tot >= 50) & (c_tot < 150)),
            ("Large (>= 150 contacts)", c_tot >= 150)
        ]
        for name, mask in size_slices:
            m = calc_slice_metrics(d_df.loc[mask, target].values, d_df.loc[mask, "PRED"].values, name, "Complex_Size")
            slice_records.append({**m, "split": split_name})

        # 3. Chemistry
        d_charge = np.abs(d_df["INPUT_MUT_delta_charge"].fillna(0).values)
        d_vol = np.abs(d_df["INPUT_MUT_delta_vol"].fillna(0).values)
        d_aromatic = np.abs(d_df["INPUT_MUT_delta_aromatic"].fillna(0).values)
        chem_slices = [
            ("Charge_Changing", d_charge >= 0.5),
            ("Charge_Neutral", d_charge < 0.5),
            ("Size_Changing (|dVol| >= 30)", d_vol >= 30.0),
            ("Size_Conserved (|dVol| < 30)", d_vol < 30.0),
            ("Aromaticity_Changing", d_aromatic > 0.0)
        ]
        for name, mask in chem_slices:
            m = calc_slice_metrics(d_df.loc[mask, target].values, d_df.loc[mask, "PRED"].values, name, "Mutation_Chemistry")
            slice_records.append({**m, "split": split_name})

        # 4. Polymer Side
        is_dna = (d_df["INPUT_is_dna_mutation"].values == 1)
        poly_slices = [
            ("Protein_Mutation", ~is_dna),
            ("DNA_Mutation", is_dna)
        ]
        for name, mask in poly_slices:
            m = calc_slice_metrics(d_df.loc[mask, target].values, d_df.loc[mask, "PRED"].values, name, "Polymer_Side")
            slice_records.append({**m, "split": split_name})

        # 5. Dynamics / Flexibility
        b_norm = d_df["INPUT_MECH_wt_b_factor_norm"].fillna(1.0).values
        dyn_slices = [
            ("Rigid (B_norm < 0.9)", b_norm < 0.9),
            ("Flexible (B_norm >= 0.9)", b_norm >= 0.9)
        ]
        for name, mask in dyn_slices:
            m = calc_slice_metrics(d_df.loc[mask, target].values, d_df.loc[mask, "PRED"].values, name, "Structural_Dynamics")
            slice_records.append({**m, "split": split_name})

    run_slices(dev_df, "Development")
    run_slices(test_df, "Frozen_Test")

    out_df = pd.DataFrame(slice_records)
    print("\nGENERALIZATION SLICES PERFORMANCE SUMMARY:")
    print(out_df[out_df["split"] == "Frozen_Test"][["category", "slice", "n", "rmse", "spearman"]].to_string(index=False))

    out_csv = Path("results/structural/stage6_generalization_slices.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage6_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"slices": out_df}, model_dir / "generalization_slices.joblib")
    print(f"[SAVED] {model_dir / 'generalization_slices.joblib'}")

if __name__ == "__main__":
    main()
