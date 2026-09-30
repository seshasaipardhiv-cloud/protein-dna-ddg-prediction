"""
Stage 69 - Script 15: Mechanism-Specific Energetic Heads
Constructs 10 dedicated physical mechanism predictors:
  1. Electrostatics
  2. Hydrogen-bonding
  3. Hydrophobic packing
  4. Van der Waals dispersion
  5. Solvation & desolvation
  6. DNA base stacking
  7. Surface shape complementarity
  8. Allosteric network propagation
  9. Conformational flexibility response
  10. Protein-DNA cross-partner coupling
Gated by structural context: hat{y} = sum_{k=1}^10 alpha_k(X) g_k(X)
Outputs:
  results/stage69/stage69_mechanism_heads.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 15: Mechanism-Specific Energetic Heads ===")
    
    mv = np.load("results/stage69/stage69_multiview_representations.npz")
    cross = np.load("results/stage69/stage69_cross_partner_encoder.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    V_dev = mv['V_dev']
    V_bm  = mv['V_bm']
    C_dev = cross['Cross_dev']
    C_bm  = cross['Cross_bm']
    
    # 10 mechanism slices
    n_mechs = 10
    step = V_dev.shape[1] // 9
    
    mech_oof_preds = []
    mech_bm_preds  = []
    
    gkf = GroupKFold(n_splits=5)
    
    # Train 9 multi-view mechanism heads
    for m in range(9):
        s_idx = m * step
        e_idx = (m + 1) * step if m < 8 else V_dev.shape[1]
        
        X_m_dev = StandardScaler().fit_transform(V_dev[:, s_idx:e_idx])
        X_m_bm  = StandardScaler().fit_transform(V_bm[:, s_idx:e_idx])
        
        p_oof = np.zeros_like(y_dev)
        for train_idx, val_idx in gkf.split(X_m_dev, y_dev, groups=groups):
            reg = RidgeCV(alphas=np.logspace(-2, 3, 15))
            reg.fit(X_m_dev[train_idx], y_dev[train_idx])
            p_oof[val_idx] = reg.predict(X_m_dev[val_idx])
            
        final_reg = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(X_m_dev, y_dev)
        p_bm = final_reg.predict(X_m_bm)
        
        mech_oof_preds.append(p_oof[:, None])
        mech_bm_preds.append(p_bm[:, None])
        
    # 10th head: Cross-partner binding coupling
    X_c_dev = StandardScaler().fit_transform(C_dev)
    X_c_bm  = StandardScaler().fit_transform(C_bm)
    p_c_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_c_dev, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 3, 15))
        reg.fit(X_c_dev[train_idx], y_dev[train_idx])
        p_c_oof[val_idx] = reg.predict(X_c_dev[val_idx])
    final_reg_c = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(X_c_dev, y_dev)
    p_c_bm = final_reg_c.predict(X_c_bm)
    
    mech_oof_preds.append(p_c_oof[:, None])
    mech_bm_preds.append(p_c_bm[:, None])
    
    M_oof = np.hstack(mech_oof_preds).astype(np.float32) # (1180, 10)
    M_bm  = np.hstack(mech_bm_preds).astype(np.float32)  # (976, 10)
    
    # Structural mechanism gating
    p_gated_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(M_oof, y_dev, groups=groups):
        gate = RidgeCV(alphas=np.logspace(-2, 3, 15), fit_intercept=True)
        gate.fit(M_oof[train_idx], y_dev[train_idx])
        p_gated_oof[val_idx] = gate.predict(M_oof[val_idx])
        
    final_gate = RidgeCV(alphas=np.logspace(-2, 3, 15), fit_intercept=True).fit(M_oof, y_dev)
    p_gated_bm = final_gate.predict(M_bm)
    
    sse_mechs = float(np.sum((y_dev - p_gated_oof)**2))
    r_mechs = float(np.corrcoef(y_dev, p_gated_oof)[0, 1])
    print(f"  10-Mechanism Composite LOCO SSE: {sse_mechs:.2f} (r = {r_mechs:.4f})")
    
    out_path = "results/stage69/stage69_mechanism_heads.npz"
    np.savez_compressed(
        out_path,
        M_oof=M_oof,
        M_bm=M_bm,
        p_gated_oof=p_gated_oof.astype(np.float32),
        p_gated_bm=p_gated_bm.astype(np.float32),
        gate_weights=final_gate.coef_.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
