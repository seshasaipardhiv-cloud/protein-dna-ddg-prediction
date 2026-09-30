"""
Stage 67 - Script 04: Build Complete WT/MUT Structural Pairs
Constructs the paired-state structural tensors:
  - X_WT: Complete WT interface & atomic state
  - X_MUT: Complete MUT interface & atomic state
  - Delta_X = X_MUT - X_WT (directional mutation transformation)
  - Joint_X = X_WT direct_sum X_MUT (contextual baseline preservation)
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 04: Building Complete WT/MUT Structural Pairs ===")

    # Load multi-scale graph shells and physics for train and benchmark
    mg_tr = np.load("data/stage2_features/multiscale_graphs_train.npz")
    mg_bm = np.load("data/stage2_features/multiscale_graphs_benchmark.npz")

    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")

    # Load interface transformations from Stage 65 / 66
    d65 = np.load("results/stage65/stage65_interface_transformations.npz")

    # 1. WT State: Shells at 10A + WT contacts & SASA
    wt_graph_tr = mg_tr['z_wt_10A']
    wt_graph_bm = mg_bm['z_wt_10A']

    wt_phys_cols = ['N_contacts_total', 'RSA_complex', 'RSA_free', 'WT_SASA_A2', 'E_contact_potential',
                    'N_HB_sidechain', 'N_HB_backbone', 'RIN_Degree', 'RIN_Closeness', 'Min_DNA_Distance_A']
    wt_phys_tr = phys_tr[wt_phys_cols].fillna(0.0).values
    wt_phys_bm = phys_bm[wt_phys_cols].fillna(0.0).values

    X_WT_tr = np.hstack([wt_graph_tr, wt_phys_tr])
    X_WT_bm = np.hstack([wt_graph_bm, wt_phys_bm])

    # 2. MUT State: Shells at 10A + MUT features
    mut_graph_tr = mg_tr['z_mut_10A']
    mut_graph_bm = mg_bm['z_mut_10A']

    # MUT physics features = WT + Delta
    mut_phys_cols = ['Delta_SASA_A2', 'Delta_Volume', 'Delta_Hydropathy', 'Delta_Charge',
                     'Delta_Interface_Contacts', 'Delta_vdW_Energy', 'Delta_Elec_Energy']
    delta_phys_tr = phys_tr[mut_phys_cols].fillna(0.0).values
    delta_phys_bm = phys_bm[mut_phys_cols].fillna(0.0).values

    X_MUT_tr = np.hstack([mut_graph_tr, delta_phys_tr])
    X_MUT_bm = np.hstack([mut_graph_bm, delta_phys_bm])

    # 3. Directional Transformation Delta_X = X_MUT - X_WT (aligned multi-shell differences)
    delta_shells_tr = np.hstack([mg_tr['z_delta_5A'], mg_tr['z_delta_10A'], mg_tr['z_delta_15A'], mg_tr['z_delta_20A']])
    delta_shells_bm = np.hstack([mg_bm['z_delta_5A'], mg_bm['z_delta_10A'], mg_bm['z_delta_15A'], mg_bm['z_delta_20A']])

    delta_E_tr = d65['Delta_E_tr']
    delta_E_bm = d65['Delta_E_b']

    Delta_X_tr = np.hstack([delta_shells_tr, delta_phys_tr, delta_E_tr])
    Delta_X_bm = np.hstack([delta_shells_bm, delta_phys_bm, delta_E_bm])

    # 4. Joint state X_WT direct_sum X_MUT
    scaler_wt = StandardScaler()
    scaler_mut = StandardScaler()
    scaler_delta = StandardScaler()

    X_WT_tr_s = scaler_wt.fit_transform(X_WT_tr)
    X_WT_bm_s = scaler_wt.transform(X_WT_bm)

    X_MUT_tr_s = scaler_mut.fit_transform(X_MUT_tr)
    X_MUT_bm_s = scaler_mut.transform(X_MUT_bm)

    Delta_X_tr_s = scaler_delta.fit_transform(Delta_X_tr)
    Delta_X_bm_s = scaler_delta.transform(Delta_X_bm)

    Joint_X_tr = np.hstack([X_WT_tr_s, X_MUT_tr_s])
    Joint_X_bm = np.hstack([X_WT_bm_s, X_MUT_bm_s])

    out_path = "results/stage67/stage67_wt_mut_structural_pairs.npz"
    np.savez_compressed(
        out_path,
        X_WT_tr=X_WT_tr_s,
        X_WT_bm=X_WT_bm_s,
        X_MUT_tr=X_MUT_tr_s,
        X_MUT_bm=X_MUT_bm_s,
        Delta_X_tr=Delta_X_tr_s,
        Delta_X_bm=Delta_X_bm_s,
        Joint_X_tr=Joint_X_tr,
        Joint_X_bm=Joint_X_bm
    )

    print(f"  X_WT shape:    {X_WT_tr_s.shape} (dev), {X_WT_bm_s.shape} (bench)")
    print(f"  X_MUT shape:   {X_MUT_tr_s.shape} (dev), {X_MUT_bm_s.shape} (bench)")
    print(f"  Delta_X shape: {Delta_X_tr_s.shape} (dev), {Delta_X_bm_s.shape} (bench)")
    print(f"  Joint_X shape: {Joint_X_tr.shape} (dev), {Joint_X_bm.shape} (bench)")
    print(f"  Saved structural pairs to {out_path}")

if __name__ == "__main__":
    main()
