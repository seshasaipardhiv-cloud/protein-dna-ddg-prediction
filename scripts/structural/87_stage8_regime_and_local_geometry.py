"""
Stage 8 - Script 87: Local Pairwise Distance Perturbation & Structural Regime Analysis
Implements Part N (Strong Local Geometry Target: Delta d_ij = d_MUT - d_WT)
and Part O (Error Decomposition across distance shells, chemistry, and interface depth).
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

def main():
    print("=" * 70)
    print("STAGE 8 - SCRIPT 87: LOCAL PAIRWISE DISTANCE PERTURBATION (DELTA d_ij)")
    print("=" * 70)

    edges_path = Path("data/structural/contact_edges_dataset.parquet")
    if not edges_path.exists():
        print(f"Error: {edges_path} not found.")
        sys.exit(1)

    df_edges = pd.read_parquet(edges_path)
    print(f"Loaded contact edges dataset: {len(df_edges)} rows, {len(df_edges.columns)} columns")

    # Focus on experimental subset
    exp_edges = df_edges[df_edges["is_experimental"] == True].copy().reset_index(drop=True)
    dev_edges = exp_edges[exp_edges["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_edges = exp_edges[exp_edges["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Experimental edges - Dev: {len(dev_edges)}, Frozen Test: {len(test_edges)}")

    # Target: Delta d_ij = TARGET_edge_mut_dist - INPUT_edge_wt_dist
    dev_edges["TARGET_delta_dist"] = dev_edges["TARGET_edge_mut_dist"] - dev_edges["INPUT_edge_wt_dist"]
    test_edges["TARGET_delta_dist"] = test_edges["TARGET_edge_mut_dist"] - test_edges["INPUT_edge_wt_dist"]

    edge_feats = [c for c in dev_edges.columns if c.startswith("INPUT_")]
    print(f"Number of edge input features: {len(edge_feats)}")

    scaler = StandardScaler()
    X_dev = scaler.fit_transform(dev_edges[edge_feats].fillna(0).values)
    X_test = scaler.transform(test_edges[edge_feats].fillna(0).values)

    y_dev = dev_edges["TARGET_delta_dist"].values
    y_test = test_edges["TARGET_delta_dist"].values

    # Train Suite of Local Distance Models
    models = {
        "Ridge": Ridge(alpha=10.0),
        "Huber": HuberRegressor(alpha=10.0, max_iter=500),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
    }

    metrics_list = []
    test_preds = {}

    for name, model in models.items():
        model.fit(X_dev, y_dev)
        p_test = model.predict(X_test)
        test_preds[name] = p_test
        
        sp = spearmanr(y_test, p_test)[0]
        pr = pearsonr(y_test, p_test)[0]
        rmse = np.sqrt(mean_squared_error(y_test, p_test))
        mae = mean_absolute_error(y_test, p_test)
        r2 = r2_score(y_test, p_test)
        
        print(f"Model: {name:<18} | Spearman: {sp:+.4f} | Pearson: {pr:+.4f} | RMSE: {rmse:6.2f} | MAE: {mae:6.2f} | R2: {r2:+.4f}")
        metrics_list.append({
            "target": "Delta_d_ij",
            "model": name,
            "spearman": sp,
            "pearson": pr,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "n_test": len(y_test)
        })

    # Save Predictions to Parquet
    for name, p in test_preds.items():
        test_edges[f"PRED_delta_dist_{name}"] = p
    
    out_preds_path = Path("results/structural/stage8_local_geometry_predictions.parquet")
    out_preds_path.parent.mkdir(parents=True, exist_ok=True)
    test_edges.to_parquet(out_preds_path, index=False)
    print(f"\n[SAVED] {out_preds_path}")

    # -------------------------------------------------------------
    # PART N & O: STRATIFIED ERROR DECOMPOSITION (BEST MODEL: Ridge/RF)
    # -------------------------------------------------------------
    best_model_name = "Ridge"
    test_edges["pred_best"] = test_preds[best_model_name]
    test_edges["error_abs"] = np.abs(test_edges["pred_best"] - test_edges["TARGET_delta_dist"])
    test_edges["error_sq"] = (test_edges["pred_best"] - test_edges["TARGET_delta_dist"])**2

    decomp_records = []

    # 1. Error vs Distance to Mutation Site
    print("\n--- ERROR DECOMPOSITION: BY DISTANCE TO MUTATION SITE ---")
    d_mut = test_edges["INPUT_edge_dist_to_mutation"].values
    shells = [
        ("Direct Mutation Site (dist <= 4A)", d_mut <= 4.0),
        ("First Shell (4A < dist <= 8A)", (d_mut > 4.0) & (d_mut <= 8.0)),
        ("Second Shell (8A < dist <= 12A)", (d_mut > 8.0) & (d_mut <= 12.0)),
        ("Distal Region (dist > 12A)", d_mut > 12.0)
    ]
    for label, mask in shells:
        sub = test_edges[mask]
        n = len(sub)
        if n >= 5:
            sp = spearmanr(sub["TARGET_delta_dist"], sub["pred_best"])[0]
            mae = sub["error_abs"].mean()
            rmse = np.sqrt(sub["error_sq"].mean())
            mean_actual = sub["TARGET_delta_dist"].mean()
            std_actual = sub["TARGET_delta_dist"].std()
            print(f"Shell: {label:<35} | N: {n:<4} | Spearman: {sp:+.4f} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | Mean Actual: {mean_actual:+6.2f} (std {std_actual:.2f})")
            decomp_records.append({
                "category": "distance_shell",
                "slice": label,
                "n_samples": n,
                "spearman": sp,
                "mae": mae,
                "rmse": rmse,
                "mean_actual": mean_actual,
                "std_actual": std_actual
            })

    # 2. Error vs Interface Depth (Core vs Peripheral vs Candidate)
    print("\n--- ERROR DECOMPOSITION: BY INTERFACE DEPTH ---")
    wt_d = test_edges["INPUT_edge_wt_dist"].values
    depths = [
        ("Core Contact (wt_dist <= 3.5A)", wt_d <= 3.5),
        ("Peripheral Contact (3.5A < wt_dist <= 4.5A)", (wt_d > 3.5) & (wt_d <= 4.5)),
        ("Candidate Shell (4.5A < wt_dist <= 6.0A)", (wt_d > 4.5) & (wt_d <= 6.0)),
        ("Outer Candidate (wt_dist > 6.0A)", wt_d > 6.0),
    ]
    for label, mask in depths:
        sub = test_edges[mask]
        n = len(sub)
        if n >= 5:
            sp = spearmanr(sub["TARGET_delta_dist"], sub["pred_best"])[0]
            mae = sub["error_abs"].mean()
            rmse = np.sqrt(sub["error_sq"].mean())
            mean_actual = sub["TARGET_delta_dist"].mean()
            std_actual = sub["TARGET_delta_dist"].std()
            print(f"Depth: {label:<45} | N: {n:<4} | Spearman: {sp:+.4f} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f}")
            decomp_records.append({
                "category": "interface_depth",
                "slice": label,
                "n_samples": n,
                "spearman": sp,
                "mae": mae,
                "rmse": rmse,
                "mean_actual": mean_actual,
                "std_actual": std_actual
            })

    # 3. Error vs Mutation Chemical Class Change
    print("\n--- ERROR DECOMPOSITION: BY MUTATION CHEMICAL CLASS ---")
    # Identify chemical transitions from charge / hydro features
    d_mw = test_edges["INPUT_edge_mut_delta_mw"].values
    d_charge = test_edges["INPUT_edge_mut_delta_charge"].values
    d_hydro = test_edges["INPUT_edge_mut_delta_hydro"].values
    
    classes = [
        ("Charge Altering (delta_charge != 0)", d_charge != 0),
        ("Charge Neutral (delta_charge == 0)", d_charge == 0),
        ("Hydrophobic Shift (|delta_hydro| >= 1.5)", np.abs(d_hydro) >= 1.5),
        ("Large Size Change (|delta_mw| >= 30)", np.abs(d_mw) >= 30.0),
        ("Small Size Change (|delta_mw| < 30)", np.abs(d_mw) < 30.0),
    ]
    for label, mask in classes:
        sub = test_edges[mask]
        n = len(sub)
        if n >= 5:
            sp = spearmanr(sub["TARGET_delta_dist"], sub["pred_best"])[0]
            mae = sub["error_abs"].mean()
            rmse = np.sqrt(sub["error_sq"].mean())
            print(f"Class: {label:<45} | N: {n:<4} | Spearman: {sp:+.4f} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f}")
            decomp_records.append({
                "category": "chemical_class",
                "slice": label,
                "n_samples": n,
                "spearman": sp,
                "mae": mae,
                "rmse": rmse,
                "mean_actual": sub["TARGET_delta_dist"].mean(),
                "std_actual": sub["TARGET_delta_dist"].std()
            })

    # Save metrics and error decomposition tables
    df_metrics = pd.DataFrame(metrics_list)
    out_metrics_path = Path("reports/stage8_local_geometry_metrics.csv")
    df_metrics.to_csv(out_metrics_path, index=False)
    print(f"\n[SAVED] {out_metrics_path}")

    df_decomp = pd.DataFrame(decomp_records)
    out_decomp_path = Path("reports/stage8_error_decomposition.csv")
    df_decomp.to_csv(out_decomp_path, index=False)
    print(f"[SAVED] {out_decomp_path}")

    print("\nSTAGE 8 - SCRIPT 87 COMPLETE!")

if __name__ == "__main__":
    main()
