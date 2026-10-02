"""
Stage 95 - Script 05: Mechanism-Specific Transferability Gates
Author: Antigravity AI
Date: October 2026

Mission:
Build and evaluate individual complex-level transferability gates for the 6 core mechanisms:
1. G_base(C)       : P(base-readout correction transfers safely to complex C)
2. G_phosphate(C)  : P(phosphate-contact correction transfers safely to complex C)
3. G_packing(C)    : P(packing/cavity correction transfers safely to complex C)
4. G_elec(C)       : P(electrostatic correction transfers safely to complex C)
5. G_coupling(C)   : P(structural coupling correction transfers safely to complex C)
6. G_steric(C)     : P(steric disruption correction transfers safely to complex C)

Outputs:
- results/stage95/STAGE95_MECHANISM_TRANSFERABILITY.csv
- results/stage95/stage95_mech_gates_oof.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from scipy.stats import pearsonr

MECHANISMS = [
    'base_readout',
    'phosphate_contact',
    'packing_cavity',
    'electrostatic',
    'structural_coupling',
    'steric_disruption'
]

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 05: MECHANISM-SPECIFIC TRANSFERABILITY GATES")
    print("=" * 80)
    
    meta_path = "results/stage95/STAGE95_TRANSFERABILITY_META.csv"
    mut_path = "results/stage95/stage95_mutation_episodes.parquet"
    assert os.path.exists(meta_path), f"Missing {meta_path}"
    assert os.path.exists(mut_path), f"Missing {mut_path}"
    
    df_meta = pd.read_csv(meta_path)
    df_mut = pd.read_parquet(mut_path)
    
    context_cols = [
        'total_atoms', 'protein_residues', 'dna_residues', 'interface_residues', 'interface_ratio',
        'close_contacts_4A', 'contact_density', 'mean_interface_dist',
        'iface_charged_frac', 'iface_hydrophobic_frac', 'iface_aromatic_frac', 'iface_polar_frac',
        'mech_frac_base_readout', 'mech_frac_phosphate', 'mech_frac_electrostatic',
        'mech_frac_packing', 'mech_frac_steric', 'mech_frac_structural', 'mech_frac_non_interface',
        'mean_mech_strength', 'max_mech_strength', 'mean_buried_vol_loss', 'mean_debye_field',
        'mean_burial_frac', 'mean_dna_proximity', 'mean_crowding', 'std_mech_strength'
    ]
    
    X = df_meta[context_cols].values
    n_complexes = len(df_meta)
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    mech_records = []
    mech_oof_gates = {}
    
    print("\nTraining Mechanism-Specific Meta-Gates across 258 complexes (5-Fold CV)...")
    for m in MECHANISMS:
        z_m = df_meta[f"z_{m}"].values
        u_m = df_meta[f"u_{m}"].values
        
        oof_p = np.zeros(n_complexes)
        for tr_idx, val_idx in kf.split(X):
            rf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=15, random_state=42)
            rf.fit(X[tr_idx], z_m[tr_idx])
            oof_p[val_idx] = rf.predict_proba(X[val_idx])[:, 1]
            
        mech_oof_gates[f"gate_{m}"] = oof_p
        
        # Performance metrics
        pos_rate = float(np.mean(z_m))
        auc = roc_auc_score(z_m, oof_p) if len(np.unique(z_m)) > 1 else 0.5
        brier = brier_score_loss(z_m, oof_p)
        acc = accuracy_score(z_m, oof_p >= 0.5)
        corr_u, _ = pearsonr(oof_p, u_m)
        
        mech_records.append({
            "mechanism": m,
            "positive_transfer_rate": round(pos_rate, 4),
            "positive_complex_count": int(np.sum(z_m)),
            "mean_complex_utility": round(float(np.mean(u_m)), 5),
            "roc_auc": round(auc, 4),
            "brier_score": round(brier, 4),
            "accuracy": round(acc, 4),
            "corr_gate_utility": round(corr_u, 4)
        })
        
    df_mech_summary = pd.DataFrame(mech_records).sort_values(by="mean_complex_utility", ascending=False)
    out_csv = "results/stage95/STAGE95_MECHANISM_TRANSFERABILITY.csv"
    df_mech_summary.to_csv(out_csv, index=False)
    
    print("\n[MECHANISM TRANSFERABILITY GATE PERFORMANCE SUMMARY]")
    print(df_mech_summary.to_string(index=False))
    
    # Save OOF mechanism gate predictions
    df_mech_oof = pd.DataFrame({
        "complex_id": df_meta["complex_id"],
        "pdb_id": df_meta["pdb_id"],
        **mech_oof_gates
    })
    out_parquet = "results/stage95/stage95_mech_gates_oof.parquet"
    df_mech_oof.to_parquet(out_parquet, index=False)
    
    # Compute combined mechanism-gated performance on development cohort
    df_merged = pd.merge(df_mut, df_mech_oof, on="complex_id", how="left")
    y_true = df_merged["y_true"].values
    y_s76 = df_merged["y_stage76"].values
    
    c_mech_gated = np.zeros(len(df_merged))
    for m in MECHANISMS:
        c_mech_gated += df_merged[f"c_{m}"].values * df_merged[f"gate_{m}"].values
        
    y_mech_gated = y_s76 + c_mech_gated
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    sse_mech = float(np.sum((y_true - y_mech_gated) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    print(f"\n[DEVELOPMENT IMPACT OF MECHANISM-SPECIFIC GATING]")
    print(f"  Stage 76 Baseline SSE:       {sse_s76:.4f} (R2 = {1.0 - sse_s76/sst:.6f})")
    print(f"  Mechanism-Gated Dev SSE:     {sse_mech:.4f} (R2 = {1.0 - sse_mech/sst:.6f})")
    print(f"  Delta SSE:                   {sse_mech - sse_s76:+.4f}")
    print(f"  Delta R2:                    {(1.0 - sse_mech/sst) - (1.0 - sse_s76/sst):+.6f}")
    
    print(f"\nSaved outputs:")
    print(f"  - {out_csv}")
    print(f"  - {out_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()
