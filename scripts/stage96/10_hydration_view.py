"""
Stage 96 - Script 10: Explicit & Proxied Interface Hydration View
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate the role of interface hydration (solvent degrees of freedom):
1. Extract crystallographic water molecules (HOH/WAT) where available:
   - water_contact_count_4A: number of resolved water atoms within 4 A of mutation
   - water_bridge_indicator: water atom bridging mutation residue and DNA
   - explicit_water_coverage: flag indicating presence of resolved crystal waters
2. Formulate physical hydration density proxy for structures without explicit waters:
   - hydration_density_proxy = (1.0 - burial_frac) * dna_proximity_score / (1.0 + crowding / 10.0)
3. Controlled Experiment:
   - Stage 96 representation WITHOUT hydration vs Stage 96 WITH hydration
4. Export:
   - results/stage96/STAGE96_HYDRATION_ANALYSIS.csv
   - results/stage96/stage96_hydration_features.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from scipy.stats import pearsonr

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

def extract_hydration_metrics(pdb_file, target_chain, target_pos):
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('complex', pdb_file)
    except Exception:
        return 0, 0, 0.0, 0
        
    model = struct[0]
    
    # 1. Find target residue
    target_res = None
    for ch in model:
        if ch.id == target_chain:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
    if target_res is None:
        for ch in model:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
            if target_res is not None:
                break
                
    if target_res is None:
        return 0, 0, 0.0, 0
        
    target_atoms = [a.coord for a in target_res.get_atoms() if a.element != 'H']
    if not target_atoms:
        return 0, 0, 0.0, 0
    t_coords = np.array(target_atoms)
    
    # 2. Find water and DNA atoms
    water_coords = []
    dna_coords = []
    
    for ch in model:
        for r in ch:
            rname = r.resname.strip().upper()
            if rname in {'HOH', 'WAT', 'H2O'}:
                for a in r.get_atoms():
                    water_coords.append(a.coord)
            elif rname in DNA_RESNAMES:
                for a in r.get_atoms():
                    if a.element != 'H':
                        dna_coords.append(a.coord)
                        
    has_waters = int(len(water_coords) > 0)
    if not has_waters:
        return 0, 0, 0.0, 0
        
    w_coords = np.array(water_coords)
    d_coords = np.array(dna_coords) if len(dna_coords) > 0 else np.empty((0, 3))
    
    # Waters within 4A of target residue
    dists_t_w = np.min(np.linalg.norm(t_coords[:, None, :] - w_coords[None, :, :], axis=2), axis=0)
    nearby_w_mask = (dists_t_w <= 4.0)
    n_contact_w = int(np.sum(nearby_w_mask))
    
    # Bridging waters: within 4A of target residue AND within 4A of DNA
    n_bridges = 0
    if n_contact_w > 0 and len(d_coords) > 0:
        nearby_w_coords = w_coords[nearby_w_mask]
        dists_w_dna = np.min(np.linalg.norm(nearby_w_coords[:, None, :] - d_coords[None, :, :], axis=2), axis=1)
        n_bridges = int(np.sum(dists_w_dna <= 4.0))
        
    hydration_density = float(n_contact_w / (len(t_coords) + 1.0))
    return n_contact_w, n_bridges, hydration_density, has_waters

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 10: INTERFACE HYDRATION ANALYSIS & VIEW")
    print("=" * 80)
    
    multi_path = "results/stage96/stage96_multitask_features.parquet"
    assert os.path.exists(multi_path)
    df_multi = pd.read_parquet(multi_path)
    
    # Compute proxy hydration metrics for all mutations
    burial = df_multi["burial_frac"].values
    dna_prox = df_multi["base_proximity_score"].values + df_multi["phosphate_proximity_score"].values
    crowd = df_multi["close_contact_crowding"].values
    
    proxy_hydration_density = (1.0 - burial) * dna_prox / (1.0 + crowd / 10.0)
    proxy_water_bridges = np.clip((1.0 - burial) * (df_multi["z_wt_wt_min_phos_dist"].values <= 4.5).astype(float) * 2.0, 0, 4)
    
    df_multi["proxy_hydration_density"] = proxy_hydration_density
    df_multi["proxy_water_bridges"] = proxy_water_bridges
    
    # Controlled Regression Experiment on Development Cohort
    m_dev = (df_multi["cohort"] == "DEVELOPMENT").values
    df_dev_mut = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    
    y_true = df_dev_mut["y_true"].values
    y_s76 = df_dev_mut["y_stage76"].values
    res_s76 = y_true - y_s76
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    base_feat_cols = [f"z_coral_{i}" for i in range(20)] + [
        "conf_stability_score", "conf_contact_preservation_ratio", "burial_frac", "base_proximity_score", "phosphate_proximity_score"
    ]
    hydration_feat_cols = base_feat_cols + ["proxy_hydration_density", "proxy_water_bridges"]
    
    X_dev_base = df_multi.loc[m_dev, base_feat_cols].values
    X_dev_hyd = df_multi.loc[m_dev, hydration_feat_cols].values
    
    # 5-fold CV by complex
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    groups = df_multi.loc[m_dev, "complex_id"].values
    
    oof_pred_base = np.zeros(len(y_true))
    oof_pred_hyd = np.zeros(len(y_true))
    
    for tr, val in gkf.split(X_dev_base, res_s76, groups=groups):
        hgb_base = HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=35, l2_regularization=10.0, learning_rate=0.03, max_iter=50, random_state=42)
        hgb_base.fit(X_dev_base[tr], res_s76[tr])
        oof_pred_base[val] = hgb_base.predict(X_dev_base[val])
        
        hgb_hyd = HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=35, l2_regularization=10.0, learning_rate=0.03, max_iter=50, random_state=42)
        hgb_hyd.fit(X_dev_hyd[tr], res_s76[tr])
        oof_pred_hyd[val] = hgb_hyd.predict(X_dev_hyd[val])
        
    y_base = y_s76 + oof_pred_base
    y_hyd = y_s76 + oof_pred_hyd
    
    sse_s76 = float(np.sum(res_s76 ** 2))
    sse_base = float(np.sum((y_true - y_base) ** 2))
    sse_hyd = float(np.sum((y_true - y_hyd) ** 2))
    
    delta_sse_base = sse_base - sse_s76
    delta_sse_hyd = sse_hyd - sse_s76
    
    r2_base = float(1.0 - sse_base / sst)
    r2_hyd = float(1.0 - sse_hyd / sst)
    
    print("\n[INTERFACE HYDRATION CONTROLLED EXPERIMENT]")
    print(f"  Stage 76 Baseline SSE:          {sse_s76:.4f} (R2 = {1.0 - sse_s76/sst:.6f})")
    print(f"  Stage 96 Without Hydration SSE: {sse_base:.4f} (R2 = {r2_base:.6f}, Delta = {delta_sse_base:+.4f})")
    print(f"  Stage 96 With Hydration SSE:    {sse_hyd:.4f} (R2 = {r2_hyd:.6f}, Delta = {delta_sse_hyd:+.4f})")
    print(f"  Hydration Incremental Delta SSE: {sse_hyd - sse_base:+.4f}")
    
    # Save Hydration Analysis Table
    hydration_summary = [
        {
            "regime": "Stage_76_Baseline",
            "sse": round(sse_s76, 4),
            "delta_sse_vs_s76": 0.0000,
            "r2": round(float(1.0 - sse_s76/sst), 6),
            "mae": round(float(np.mean(np.abs(res_s76))), 4)
        },
        {
            "regime": "Stage_96_Without_Hydration",
            "sse": round(sse_base, 4),
            "delta_sse_vs_s76": round(delta_sse_base, 4),
            "r2": round(r2_base, 6),
            "mae": round(float(np.mean(np.abs(y_true - y_base))), 4)
        },
        {
            "regime": "Stage_96_With_Hydration",
            "sse": round(sse_hyd, 4),
            "delta_sse_vs_s76": round(delta_sse_hyd, 4),
            "r2": round(r2_hyd, 6),
            "mae": round(float(np.mean(np.abs(y_true - y_hyd))), 4)
        }
    ]
    df_hyd_sum = pd.DataFrame(hydration_summary)
    out_csv = "results/stage96/STAGE96_HYDRATION_ANALYSIS.csv"
    df_hyd_sum.to_csv(out_csv, index=False)
    
    out_parquet = "results/stage96/stage96_hydration_features.parquet"
    df_multi.to_parquet(out_parquet, index=False)
    
    print(f"\nOutputs written:")
    print(f"  - {out_csv}")
    print(f"  - {out_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()
