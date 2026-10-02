"""
Stage 95 - Script 02: Pseudo-Target Episode Construction (LOCO)
Author: Antigravity AI
Date: October 2026

Mission:
Generate leave-one-complex-out (LOCO) meta-learning episodes across all 258 development complexes:
1. For each held-out complex C:
   - Fit candidate model on all other 257 complexes
   - Predict candidate corrections c_i for mutations in C
   - Measure actual transfer utility: U_C = SSE_76,C - SSE_cand,C
   - Record relative gain R_C and mutation win-rate W_C
   - Decompose into mechanism-specific corrections and utilities
2. Export:
   - results/stage95/STAGE95_PSEUDO_TARGET_EPISODES.csv (complex-level)
   - results/stage95/stage95_mutation_episodes.parquet (mutation-level)
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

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
    print("STAGE 95 - STEP 02: PSEUDO-TARGET EPISODE CONSTRUCTION (LOCO)")
    print("=" * 80)
    
    feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    assert os.path.exists(feat_path), f"Missing {feat_path}"
    df = pd.read_parquet(feat_path)
    
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76"
    ]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    y_true = df["y_true"].values
    y_s76 = df["y_stage76"].values
    res_s76 = y_true - y_s76
    
    complexes = df["complex_id"].unique()
    n_complexes = len(complexes)
    print(f"Generating LOCO episodes across {n_complexes} complexes and {len(df)} mutations...")
    
    # Pre-calculate mechanism weights per mutation for decomposition
    # Strengths:
    # base: strength_base_readout
    # phosphate: mech_phosphate_contact * phosphate_proximity_score
    # packing: strength_cavity
    # electrostatic: strength_electrostatic
    # coupling: strength_structural_coupling
    # steric: strength_steric
    
    s_base = df["strength_base_readout"].values
    s_phos = (df["mech_phosphate_contact"].values * df["phosphate_proximity_score"].values).astype(float)
    s_pack = df["strength_cavity"].values
    s_elec = df["strength_electrostatic"].values
    s_coup = df["strength_structural_coupling"].values
    s_ster = df["strength_steric"].values
    
    raw_weights = np.column_stack([s_base, s_phos, s_pack, s_elec, s_coup, s_ster])
    sum_w = np.sum(raw_weights, axis=1, keepdims=True)
    # If a mutation has zero specific mechanism score, distribute equally
    zero_mask = (sum_w[:, 0] == 0)
    mech_weights = np.where(zero_mask[:, None], 1.0 / len(MECHANISMS), raw_weights / np.maximum(sum_w, 1e-6))
    
    cand_corrections = np.zeros(len(df))
    complex_episodes = []
    
    for idx_c, comp in enumerate(complexes):
        m_val = (df["complex_id"] == comp).values
        m_tr = ~m_val
        
        # Fit candidate model strictly on the other 257 complexes
        hgb = HistGradientBoostingRegressor(
            max_depth=2,
            min_samples_leaf=40,
            l2_regularization=12.0,
            learning_rate=0.03,
            max_iter=60,
            random_state=42 + idx_c
        )
        hgb.fit(df.loc[m_tr, feature_cols].values, res_s76[m_tr])
        c_val = hgb.predict(df.loc[m_val, feature_cols].values)
        cand_corrections[m_val] = c_val
        
        # Episode metrics for complex C
        yt_c = y_true[m_val]
        s76_c = y_s76[m_val]
        res76_c = res_s76[m_val]
        cand_c = c_val
        pred_c = s76_c + cand_c
        res_cand_c = yt_c - pred_c
        
        n_mut_c = len(yt_c)
        sse76_c = float(np.sum(res76_c ** 2))
        ssecand_c = float(np.sum(res_cand_c ** 2))
        u_c = sse76_c - ssecand_c
        rel_u_c = float(u_c / (sse76_c + 1e-6))
        n_improved = int(np.sum(res_cand_c ** 2 < res76_c ** 2))
        win_rate_c = float(n_improved / n_mut_c)
        z_c = int(u_c > 0)
        
        # Mechanism breakdown within complex
        w_c = mech_weights[m_val]
        mech_u = {}
        for m_idx, m_name in enumerate(MECHANISMS):
            # Contribution of mechanism k
            c_k = cand_c * w_c[:, m_idx]
            # When mechanism k is applied alone vs s76
            res_k = yt_c - (s76_c + c_k)
            u_k = float(np.sum(res76_c ** 2) - np.sum(res_k ** 2))
            mech_u[f"u_{m_name}"] = u_k
            mech_u[f"z_{m_name}"] = int(u_k > 0)
            
        complex_episodes.append({
            "complex_id": comp,
            "pdb_id": comp[:4].upper(),
            "n_mutations": n_mut_c,
            "sse_stage76": round(sse76_c, 5),
            "sse_candidate": round(ssecand_c, 5),
            "delta_sse": round(ssecand_c - sse76_c, 5),
            "utility_U_C": round(u_c, 5),
            "rel_utility_R_C": round(rel_u_c, 5),
            "win_rate_W_C": round(win_rate_c, 4),
            "transfer_success_z_C": z_c,
            **mech_u
        })
        
    df_comp_episodes = pd.DataFrame(complex_episodes)
    out_comp_path = "results/stage95/STAGE95_PSEUDO_TARGET_EPISODES.csv"
    df_comp_episodes.to_csv(out_comp_path, index=False)
    
    # Save mutation-level table with mechanism decomposition
    df_mut = pd.DataFrame({
        "mutation_identifier": df["mutation_identifier"],
        "complex_id": df["complex_id"],
        "y_true": y_true,
        "y_stage76": y_s76,
        "residual_s76": res_s76,
        "c_candidate": cand_corrections,
        "y_candidate": y_s76 + cand_corrections,
        "residual_candidate": y_true - (y_s76 + cand_corrections),
        "sq_err_s76": res_s76 ** 2,
        "sq_err_candidate": (y_true - (y_s76 + cand_corrections)) ** 2,
        "delta_sq_err": (y_true - (y_s76 + cand_corrections)) ** 2 - res_s76 ** 2
    })
    for m_idx, m_name in enumerate(MECHANISMS):
        df_mut[f"w_{m_name}"] = mech_weights[:, m_idx]
        df_mut[f"c_{m_name}"] = cand_corrections * mech_weights[:, m_idx]
        
    out_mut_path = "results/stage95/stage95_mutation_episodes.parquet"
    df_mut.to_parquet(out_mut_path, index=False)
    
    tot_sse76 = float(np.sum(res_s76 ** 2))
    tot_ssecand = float(np.sum((res_s76 - cand_corrections) ** 2))
    n_pos = int(np.sum(df_comp_episodes["transfer_success_z_C"] == 1))
    n_neg = int(np.sum(df_comp_episodes["transfer_success_z_C"] == 0))
    
    print(f"LOCO Pseudo-Target Episodes Complete:")
    print(f"  Total Dev SSE76:      {tot_sse76:.4f}")
    print(f"  Total Dev SSE Cand:   {tot_ssecand:.4f} (Delta: {tot_ssecand - tot_sse76:+.4f})")
    print(f"  Complex Transfer Success (z_C=1): {n_pos} / {n_complexes} ({n_pos/n_complexes*100:.1f}%)")
    print(f"  Complex Transfer Failure (z_C=0): {n_neg} / {n_complexes} ({n_neg/n_complexes*100:.1f}%)")
    print(f"  Outputs saved:")
    print(f"    - {out_comp_path}")
    print(f"    - {out_mut_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
