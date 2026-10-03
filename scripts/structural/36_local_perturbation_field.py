"""
36_local_perturbation_field.py
Target D / Sections 7, 8, 27: Mutation-Centered Local Structural Perturbation Field
Protocol:
1. Performs backbone superposition of MUT onto WT excluding mutated residue.
2. Extracts residue-level perturbation field across all protein residues:
   - Ground truth displacement: disp_i = ||x_CA(i)_MUT - x_CA(i)_WT||
   - Binary perturbed node tag (disp_i >= 0.5 A or top quartile)
3. Computes strictly WT structural and mutation-conditioned features:
   - Distance from node i to mutation site Ca (INPUT_node_dist_to_mut)
   - WT crystallographic B-factor / flexibility (INPUT_node_b_factor)
   - WT DNA interface status & minimum DNA distance (INPUT_node_is_interface, INPUT_node_min_dna_dist)
   - Counterfactual mutation chemistry deltas (delta_mw, delta_vol, delta_charge, delta_hydro)
4. Trains node-level perturbation field models and evaluates:
   - Perturbed-node Precision, Recall, F1, AUROC
   - Spatial Top-10 Displacement Recall
   - Distance-displacement ranking correlation
Outputs:
- results/structural/stage4_node_perturbation_metrics.csv
- artifacts/structural/stage4_best_model/node_perturbation_model.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, precision_score,
    recall_score, f1_score, roc_auc_score
)
from Bio.PDB import PDBParser, Superimposer
import joblib

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

AA_PROPS = {
    'ALA': {'mw': 89.1, 'vol': 88.6, 'hydro': 1.8, 'charge': 0},
    'ARG': {'mw': 174.2, 'vol': 173.4, 'hydro': -4.5, 'charge': 1},
    'ASN': {'mw': 132.1, 'vol': 114.1, 'hydro': -3.5, 'charge': 0},
    'ASP': {'mw': 133.1, 'vol': 111.1, 'hydro': -3.5, 'charge': -1},
    'CYS': {'mw': 121.2, 'vol': 108.5, 'hydro': 2.5, 'charge': 0},
    'GLN': {'mw': 146.2, 'vol': 143.8, 'hydro': -3.5, 'charge': 0},
    'GLU': {'mw': 147.1, 'vol': 138.4, 'hydro': -3.5, 'charge': -1},
    'GLY': {'mw': 75.1, 'vol': 60.1, 'hydro': -0.4, 'charge': 0},
    'HIS': {'mw': 155.2, 'vol': 153.2, 'hydro': -3.2, 'charge': 0.1},
    'ILE': {'mw': 131.2, 'vol': 166.7, 'hydro': 4.5, 'charge': 0},
    'LEU': {'mw': 131.2, 'vol': 166.7, 'hydro': 3.8, 'charge': 0},
    'LYS': {'mw': 146.2, 'vol': 168.6, 'hydro': -3.9, 'charge': 1},
    'MET': {'mw': 149.2, 'vol': 162.9, 'hydro': 1.9, 'charge': 0},
    'PHE': {'mw': 165.2, 'vol': 189.9, 'hydro': 2.8, 'charge': 0},
    'PRO': {'mw': 115.1, 'vol': 112.7, 'hydro': -1.6, 'charge': 0},
    'SER': {'mw': 105.1, 'vol': 89.0, 'hydro': -0.8, 'charge': 0},
    'THR': {'mw': 119.1, 'vol': 116.1, 'hydro': -0.7, 'charge': 0},
    'TRP': {'mw': 204.2, 'vol': 227.8, 'hydro': -0.9, 'charge': 0},
    'TYR': {'mw': 181.2, 'vol': 193.6, 'hydro': -1.3, 'charge': 0},
    'VAL': {'mw': 117.1, 'vol': 140.0, 'hydro': 4.2, 'charge': 0}
}

def main():
    print("=" * 70, flush=True)
    print("STAGE 4 - SCRIPT 36: LOCAL STRUCTURAL PERTURBATION FIELD", flush=True)
    print("=" * 70, flush=True)

    master_path = Path("data/structural/structural_ml_master.parquet")
    inv_path = Path("data/structural/structure_inventory.parquet")

    df_master = pd.read_parquet(master_path)
    df_inv = pd.read_parquet(inv_path)

    merged = pd.merge(
        df_master[['pair_id', 'mutation_event_id', 'split_partition', 'cluster_30', 'is_experimental',
                   'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_hydro']],
        df_inv[['pair_id', 'tier', 'wt_pdb', 'mut_pdb', 'wt_chain', 'mut_chain', 'pos', 'wt_aa', 'mut_aa', 'wt_path', 'mut_path']],
        on='pair_id'
    )

    exp_pairs = merged[merged['is_experimental'] == True].copy()
    print(f"Extracting 3D perturbation fields across {len(exp_pairs)} experimental pairs...", flush=True)

    parser = PDBParser(QUIET=True)
    node_records = []

    for idx, row in exp_pairs.iterrows():
        wt_p = row['wt_path']
        mut_p = row['mut_path']

        if not Path(wt_p).exists() or not Path(mut_p).exists():
            continue

        try:
            s_wt = parser.get_structure('WT', wt_p)
            s_mut = parser.get_structure('MUT', mut_p)
        except Exception:
            continue

        wt_ca = {}
        mut_ca = {}
        wt_dna_coords = []

        for m in s_wt:
            for c in m:
                for r in c:
                    if r.id[0] != ' ': continue
                    rn = r.resname.strip().upper()
                    if rn in AA3 and 'CA' in r:
                        wt_ca[(c.id, r.id[1])] = r['CA']
                    elif rn in DNA3:
                        for a in r: wt_dna_coords.append(a.coord)
            break

        for m in s_mut:
            for c in m:
                for r in c:
                    if r.id[0] != ' ': continue
                    rn = r.resname.strip().upper()
                    if rn in AA3 and 'CA' in r:
                        mut_ca[(c.id, r.id[1])] = r['CA']
            break

        mut_chain = str(row['wt_chain'])
        try:
            mut_pos = int(row['pos'])
        except Exception:
            continue

        common = sorted([k for k in wt_ca.keys() if k in mut_ca and k != (mut_chain, mut_pos)])
        if len(common) < 10:
            continue

        # Superimpose MUT onto WT excluding mutated position
        fixed = [wt_ca[k] for k in common]
        moving = [mut_ca[k] for k in common]
        sup = Superimposer()
        sup.set_atoms(fixed, moving)
        sup.apply(s_mut.get_atoms())

        mut_key = (mut_chain, mut_pos)
        x_mut = wt_ca[mut_key].coord if mut_key in wt_ca else None
        if x_mut is None:
            continue

        dna_xyz = np.array(wt_dna_coords, dtype=np.float32) if len(wt_dna_coords) > 0 else None

        for k in common:
            ca_wt = wt_ca[k]
            ca_mut = mut_ca[k]
            disp = float(np.linalg.norm(ca_mut.coord - ca_wt.coord))
            d_to_mut = float(np.linalg.norm(ca_wt.coord - x_mut))
            b_factor = float(ca_wt.get_bfactor())

            # Distance to DNA
            if dna_xyz is not None and len(dna_xyz) > 0:
                dna_dist = float(np.min(np.linalg.norm(dna_xyz - ca_wt.coord, axis=1)))
                is_iface = int(dna_dist <= 8.0)
            else:
                dna_dist = 25.0
                is_iface = 0

            res_name = ca_wt.get_parent().resname.strip().upper()
            props = AA_PROPS.get(res_name, {'mw': 120.0, 'vol': 120.0, 'hydro': 0.0, 'charge': 0})

            node_records.append({
                'pair_id': row['pair_id'],
                'mutation_event_id': row['mutation_event_id'],
                'split_partition': row['split_partition'],
                'cluster_30': row['cluster_30'],
                'protein_chain': k[0],
                'res_num': k[1],
                'res_name': res_name,
                # Strictly WT and counterfactual features
                'INPUT_node_dist_to_mut': d_to_mut,
                'INPUT_node_b_factor': b_factor,
                'INPUT_node_min_dna_dist': dna_dist,
                'INPUT_node_is_interface': is_iface,
                'INPUT_node_mw': props['mw'],
                'INPUT_node_vol': props['vol'],
                'INPUT_node_hydro': props['hydro'],
                'INPUT_node_charge': props['charge'],
                'INPUT_mut_delta_mw': row['INPUT_MUT_delta_mw'],
                'INPUT_mut_delta_vol': row['INPUT_MUT_delta_vol'],
                'INPUT_mut_delta_charge': row['INPUT_MUT_delta_charge'],
                'INPUT_mut_delta_hydro': row['INPUT_MUT_delta_hydro'],
                # Ground truth targets
                'TARGET_node_displacement': disp,
                'TARGET_node_is_perturbed': int(disp >= 0.5)
            })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(exp_pairs):
            print(f"  Processed {idx + 1}/{len(exp_pairs)} pairs -> {len(node_records)} residue nodes extracted.", flush=True)

    df_nodes = pd.DataFrame(node_records)
    print(f"\nExtracted total of {len(df_nodes)} aligned residue perturbation nodes.", flush=True)

    feature_cols = [c for c in df_nodes.columns if c.startswith('INPUT_')]
    print(f"Using {len(feature_cols)} strictly WT & counterfactual features.")

    # Split masks
    dev_mask = df_nodes['split_partition'] == 'development_experimental_dev'
    test_mask = df_nodes['split_partition'] == 'final_experimental_test'

    # Model 1: Regression (Predicting Node Displacement Magnitude)
    print("\n--- Training Node Displacement Field Regressor ---", flush=True)
    scaler = StandardScaler()
    X_dev = scaler.fit_transform(df_nodes.loc[dev_mask, feature_cols].fillna(0).values)
    y_disp_dev = df_nodes.loc[dev_mask, 'TARGET_node_displacement'].values

    X_test = scaler.transform(df_nodes.loc[test_mask, feature_cols].fillna(0).values)
    y_disp_test = df_nodes.loc[test_mask, 'TARGET_node_displacement'].values

    reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    reg.fit(X_dev, y_disp_dev)

    p_dev_disp = reg.predict(X_dev)
    p_test_disp = reg.predict(X_test)

    sp_dev, _ = spearmanr(y_disp_dev, p_dev_disp)
    rmse_dev = float(np.sqrt(mean_squared_error(y_disp_dev, p_dev_disp)))
    sp_test, _ = spearmanr(y_disp_test, p_test_disp)
    rmse_test = float(np.sqrt(mean_squared_error(y_disp_test, p_test_disp)))

    print(f"Node Displacement Field (RF):")
    print(f"  Dev Set:  RMSE = {rmse_dev:.4f} A, Spearman = {sp_dev:+.4f}")
    print(f"  Test Set: RMSE = {rmse_test:.4f} A, Spearman = {sp_test:+.4f}")

    # Model 2: Classifier (Predicting Perturbed Node: disp >= 0.5 A)
    print("\n--- Training Perturbed-Node Classifier (disp >= 0.5 A) ---", flush=True)
    y_pert_dev = df_nodes.loc[dev_mask, 'TARGET_node_is_perturbed'].values
    y_pert_test = df_nodes.loc[test_mask, 'TARGET_node_is_perturbed'].values

    clf = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)
    clf.fit(X_dev, y_pert_dev)

    prob_dev = clf.predict_proba(X_dev)[:, 1]
    prob_test = clf.predict_proba(X_test)[:, 1]

    pred_dev_bin = (prob_dev >= 0.5).astype(int)
    pred_test_bin = (prob_test >= 0.5).astype(int)

    prec_dev = float(precision_score(y_pert_dev, pred_dev_bin, zero_division=0))
    rec_dev = float(recall_score(y_pert_dev, pred_dev_bin, zero_division=0))
    f1_dev = float(f1_score(y_pert_dev, pred_dev_bin, zero_division=0))
    auroc_dev = float(roc_auc_score(y_pert_dev, prob_dev))

    prec_test = float(precision_score(y_pert_test, pred_test_bin, zero_division=0))
    rec_test = float(recall_score(y_pert_test, pred_test_bin, zero_division=0))
    f1_test = float(f1_score(y_pert_test, pred_test_bin, zero_division=0))
    auroc_test = float(roc_auc_score(y_pert_test, prob_test))

    print(f"Perturbed-Node Classification (disp >= 0.5 A):")
    print(f"  Dev Set:  Precision = {prec_dev:.4f}, Recall = {rec_dev:.4f}, F1 = {f1_dev:.4f}, AUROC = {auroc_dev:.4f}")
    print(f"  Test Set: Precision = {prec_test:.4f}, Recall = {rec_test:.4f}, F1 = {f1_test:.4f}, AUROC = {auroc_test:.4f}")

    # Spatial Top-10 Recall
    print("\n--- Evaluating Spatial Top-10 Displacement Recall ---", flush=True)
    top10_recalls_dev = []
    df_nodes_dev = df_nodes[dev_mask].copy()
    df_nodes_dev['pred_disp'] = p_dev_disp

    for pid, grp in df_nodes_dev.groupby('pair_id'):
        if len(grp) >= 10:
            top_true = set(grp.sort_values('TARGET_node_displacement', ascending=False).head(10).index)
            top_pred = set(grp.sort_values('pred_disp', ascending=False).head(10).index)
            top10_recalls_dev.append(len(top_true.intersection(top_pred)) / 10.0)

    top10_recalls_test = []
    df_nodes_test = df_nodes[test_mask].copy()
    df_nodes_test['pred_disp'] = p_test_disp

    for pid, grp in df_nodes_test.groupby('pair_id'):
        if len(grp) >= 10:
            top_true = set(grp.sort_values('TARGET_node_displacement', ascending=False).head(10).index)
            top_pred = set(grp.sort_values('pred_disp', ascending=False).head(10).index)
            top10_recalls_test.append(len(top_true.intersection(top_pred)) / 10.0)

    mean_top10_dev = float(np.mean(top10_recalls_dev)) if top10_recalls_dev else np.nan
    mean_top10_test = float(np.mean(top10_recalls_test)) if top10_recalls_test else np.nan

    print(f"Mean Spatial Top-10 Recall: Dev = {mean_top10_dev:.4f}, Test = {mean_top10_test:.4f}")

    # Save metrics
    metrics = [
        {'task': 'node_displacement_magnitude', 'metric': 'Spearman', 'dev': sp_dev, 'test': sp_test},
        {'task': 'node_displacement_magnitude', 'metric': 'RMSE', 'dev': rmse_dev, 'test': rmse_test},
        {'task': 'perturbed_node_classification', 'metric': 'Precision', 'dev': prec_dev, 'test': prec_test},
        {'task': 'perturbed_node_classification', 'metric': 'Recall', 'dev': rec_dev, 'test': rec_test},
        {'task': 'perturbed_node_classification', 'metric': 'F1', 'dev': f1_dev, 'test': f1_test},
        {'task': 'perturbed_node_classification', 'metric': 'AUROC', 'dev': auroc_dev, 'test': auroc_test},
        {'task': 'spatial_top10_recall', 'metric': 'Top10_Recall', 'dev': mean_top10_dev, 'test': mean_top10_test},
    ]

    df_res = pd.DataFrame(metrics)
    out_csv = Path("results/structural/stage4_node_perturbation_metrics.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved node perturbation metrics to {out_csv}", flush=True)

    model_dir = Path("artifacts/structural/stage4_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'regressor': reg,
        'classifier': clf,
        'scaler': scaler,
        'features': feature_cols
    }, model_dir / "node_perturbation_model.joblib")
    print(f"[SAVED] Saved node perturbation models to {model_dir / 'node_perturbation_model.joblib'}", flush=True)

if __name__ == "__main__":
    main()
