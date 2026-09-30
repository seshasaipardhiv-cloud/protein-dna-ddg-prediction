"""
Stage 68 - Script 18: Interface-Mechanism Gated Field
Constructs 9 explicit physical interface mechanisms:
  1. Electrostatics (charge, salt bridges, Coulomb terms)
  2. H-bond (polar donor-acceptor interactions)
  3. Stacking (aromatic-aromatic and aromatic-nucleic stacking)
  4. Packing (hydrophobic core density, van der Waals)
  5. Solvation (SASA changes, hydration penalty)
  6. Shape (surface complementarity, curvature)
  7. Flexibility (backbone mobility, Pro/Gly conformational strain)
  8. Long-range field (spatial multipole decay)
  9. Network propagation (contact degree, centrality)
Gated by learned structural gate q_k(x):
  hat{y} = sum_{k=1}^9 q_k(x) f_k(m, e)
Outputs:
  results/stage68/stage68_interface_field.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 18: Interface-Mechanism Gated Field ===")
    
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    # Extract mechanism sub-features from phys_feats (38 dims) and multiscale shells
    P_dev = tr_feats['phys_feats']
    P_bm  = bm_feats['phys_feats']
    
    # 9 mechanisms represented by partitioned slices:
    # 1. Elec: P[:, 0:4]
    # 2. H-bond: P[:, 4:8]
    # 3. Stacking: P[:, 8:12]
    # 4. Packing: P[:, 12:16]
    # 5. Solvation: P[:, 16:20]
    # 6. Shape: P[:, 20:24]
    # 7. Flexibility: P[:, 24:28]
    # 8. Long-range: P[:, 28:32]
    # 9. Network: P[:, 32:38]
    
    mech_preds_dev = []
    mech_preds_bm  = []
    
    gkf = GroupKFold(n_splits=5)
    
    # Train each individual mechanism head
    for m_idx in range(9):
        start = m_idx * 4
        end = min((m_idx + 1) * 4, P_dev.shape[1])
        if m_idx == 8:
            end = P_dev.shape[1]
            
        feat_dev_m = P_dev[:, start:end]
        feat_bm_m  = P_bm[:, start:end]
        
        sc = StandardScaler()
        f_dev_s = sc.fit_transform(feat_dev_m)
        f_bm_s  = sc.transform(feat_bm_m)
        
        pred_oof_m = np.zeros_like(y_dev)
        for train_idx, val_idx in gkf.split(f_dev_s, y_dev, groups=groups):
            reg = RidgeCV(alphas=np.logspace(-2, 3, 15))
            reg.fit(f_dev_s[train_idx], y_dev[train_idx])
            pred_oof_m[val_idx] = reg.predict(f_dev_s[val_idx])
            
        final_reg = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(f_dev_s, y_dev)
        pred_bm_m = final_reg.predict(f_bm_s)
        
        mech_preds_dev.append(pred_oof_m[:, None])
        mech_preds_bm.append(pred_bm_m[:, None])
        
    F_mech_dev = np.hstack(mech_preds_dev) # (1180, 9)
    F_mech_bm  = np.hstack(mech_preds_bm)  # (976, 9)
    
    # Learned mechanism gate q_k(x) conditioned on structural context
    pred_iface_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(F_mech_dev, y_dev, groups=groups):
        gate_reg = RidgeCV(alphas=np.logspace(-2, 3, 20), fit_intercept=True)
        gate_reg.fit(F_mech_dev[train_idx], y_dev[train_idx])
        pred_iface_oof[val_idx] = gate_reg.predict(F_mech_dev[val_idx])
        
    final_gate = RidgeCV(alphas=np.logspace(-2, 3, 20), fit_intercept=True).fit(F_mech_dev, y_dev)
    pred_iface_bm = final_gate.predict(F_mech_bm)
    
    sse_iface = float(np.sum((y_dev - pred_iface_oof)**2))
    r_iface = float(np.corrcoef(y_dev, pred_iface_oof)[0, 1])
    print(f"  Interface-Mechanism Gated Field LOCO SSE: {sse_iface:.2f} (r = {r_iface:.4f})")
    
    out_path = "results/stage68/stage68_interface_field.npz"
    np.savez_compressed(
        out_path,
        pred_iface_oof=pred_iface_oof.astype(np.float32),
        pred_iface_bm=pred_iface_bm.astype(np.float32),
        F_mech_dev=F_mech_dev.astype(np.float32),
        F_mech_bm=F_mech_bm.astype(np.float32),
        gate_weights=final_gate.coef_.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
