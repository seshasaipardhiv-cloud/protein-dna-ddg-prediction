#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 11: ENSEMBLE THERMODYNAMIC OPERATORS (TC, TW, TS, TD, TA)
Author: Antigravity AI
Date: October 2026

Mission:
Integrate and factorize the 5 physical ensemble thermodynamic operator channels:
  - Operator A (T_C): Conformational Population Shift
      * delta_mu and delta_var across interface distances, SASA, burial, energy
  - Operator B (T_W): Hydration Reorganization
      * dynamic water shell reorganization, desolvation pathways, water lifetime
  - Operator C (T_S): Conformational Entropy & Coupling
      * rotamer entropy Delta S_chi, DNA vibrational entropy Delta S_DNA, directed coupling
  - Operator D (T_D): DNA Ensemble Deformation
      * helical groove, roll, twist, curvature mean and variance shifts
  - Operator E (T_A): Allosteric Ensemble Propagation
      * dynamic network impact, path disruption, community switching
  - Cross-Operator Interactions:
      * T_C x T_W, T_C x T_D, T_W x T_S, T_D x T_A, T_S x T_A
  - Quality Modulation & Confidence Gating:
      * Q_ensemble, CV metrics, distribution distance W_2
  - Mathematical Invariance:
      * All transition operator channels strictly reverse sign under WT <-> MUT.
      * All context features and confidence scores are symmetric.

Output:
  - results/stage99/STAGE99_THERMODYNAMIC_OPERATORS.parquet
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 11: ENSEMBLE THERMODYNAMIC OPERATOR FACTORIZATION")
    print("=" * 80)
    
    # 1. Load component parquet files
    pop_path = "results/stage99/STAGE99_POPULATION_FEATURES.parquet"
    hyd_path = "results/stage99/STAGE99_HYDRATION_ENSEMBLE.parquet"
    ent_path = "results/stage99/STAGE99_ENTROPY_FEATURES.parquet"
    dna_path = "results/stage99/STAGE99_DNA_ENSEMBLE.parquet"
    allo_path = "results/stage99/STAGE99_ALLOSTERIC_ENSEMBLE.parquet"
    dist_path = "results/stage99/STAGE99_DISTRIBUTION_DIAGNOSTICS.csv"
    qc_path = "results/stage99/STAGE99_ENSEMBLE_QC.csv"
    op98_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    
    for p in [pop_path, hyd_path, ent_path, dna_path, allo_path, dist_path, qc_path, op98_path]:
        assert os.path.exists(p), f"Missing {p}"
        
    df_pop = pd.read_parquet(pop_path)
    df_hyd = pd.read_parquet(hyd_path)
    df_ent = pd.read_parquet(ent_path)
    df_dna = pd.read_parquet(dna_path)
    df_allo = pd.read_parquet(allo_path)
    df_dist = pd.read_csv(dist_path)
    df_qc = pd.read_csv(qc_path)
    df_op98 = pd.read_parquet(op98_path)
    
    n_mut = len(df_pop)
    print(f"Loaded all 7 input feature blocks: {n_mut} mutations.")
    
    # Base columns to retain
    meta_cols = ["mutation_identifier", "cohort", "complex_id", "pdb_id", "chain_id", "position", "wild_type", "mutant"]
    df_meta = df_op98[meta_cols].copy()
    
    # 2. Extract Operator Channels
    # Operator TC: Population shift
    tc_cols = [c for c in df_pop.columns if c.startswith("trans_delta_")]
    # Operator TW: Hydration ensemble
    tw_cols = [c for c in df_hyd.columns if c.startswith("trans_delta_")]
    # Operator TS: Entropy & coupling
    ts_cols = [c for c in df_ent.columns if c.startswith("trans_delta_")]
    # Operator TD: DNA ensemble
    td_cols = [c for c in df_dna.columns if c.startswith("trans_delta_")]
    # Operator TA: Allosteric ensemble
    ta_cols = [c for c in df_allo.columns if c.startswith("trans_delta_")]
    # Directional distribution distance
    tdist_cols = [c for c in df_dist.columns if c.startswith("trans_delta_")]
    
    print(f"Operator Channels: TC={len(tc_cols)}, TW={len(tw_cols)}, TS={len(ts_cols)}, TD={len(td_cols)}, TA={len(ta_cols)}, TDist={len(tdist_cols)}")
    
    # Assemble all transition features
    df_trans = pd.concat([
        df_pop[tc_cols],
        df_hyd[tw_cols],
        df_ent[ts_cols],
        df_dna[td_cols],
        df_allo[ta_cols],
        df_dist[tdist_cols]
    ], axis=1)
    
    # 3. Canonical Operator Composites for Cross-Operator Interactions
    # Normalized canonical representations for each operator channel
    tc_norm = df_trans["trans_delta_pop_mean_base_dist"].values / 2.0 + df_trans["trans_delta_pop_mean_sasa"].values / 50.0
    tw_norm = df_trans["trans_delta_ens_water_mean"].values / 2.0 - df_trans["trans_delta_desolv_polar_sasa"].values / 50.0
    ts_norm = df_trans["trans_delta_entropy_dg_proxy"].values / 1.0
    td_norm = df_trans["trans_delta_dna_ens_mean_groove"].values / 1.0 + df_trans["trans_delta_dna_ens_mean_roll"].values / 2.0
    ta_norm = df_trans["trans_delta_allosteric_ens_mean_impact"].values / 1.0
    
    # Signed Interaction Terms: Product of a signed transition feature and symmetric context / magnitude
    # To maintain antisymmetry, interaction = (Signed Operator 1) * |Operator 2| + (Signed Operator 2) * |Operator 1|
    inter_tc_tw = 0.5 * (tc_norm * np.abs(tw_norm) + tw_norm * np.abs(tc_norm))
    inter_tc_td = 0.5 * (tc_norm * np.abs(td_norm) + td_norm * np.abs(tc_norm))
    inter_tw_ts = 0.5 * (tw_norm * np.abs(ts_norm) + ts_norm * np.abs(tw_norm))
    inter_td_ta = 0.5 * (td_norm * np.abs(ta_norm) + ta_norm * np.abs(td_norm))
    inter_ts_ta = 0.5 * (ts_norm * np.abs(ta_norm) + ta_norm * np.abs(ts_norm))
    
    df_inter = pd.DataFrame({
        "inter_ens_tc_x_tw": inter_tc_tw,
        "inter_ens_tc_x_td": inter_tc_td,
        "inter_ens_tw_x_ts": inter_tw_ts,
        "inter_ens_td_x_ta": inter_td_ta,
        "inter_ens_ts_x_ta": inter_ts_ta
    })
    
    # 4. Context Features & Quality Modulation
    ctx_pop_cols = [c for c in df_pop.columns if c.startswith("ctx_")]
    ctx_hyd_cols = [c for c in df_hyd.columns if c.startswith("ctx_")]
    ctx_ent_cols = [c for c in df_ent.columns if c.startswith("ctx_")]
    ctx_dna_cols = [c for c in df_dna.columns if c.startswith("ctx_")]
    ctx_allo_cols = [c for c in df_allo.columns if c.startswith("ctx_")]
    ctx_dist_cols = [c for c in df_dist.columns if c.startswith("ctx_")]
    
    df_ctx_ens = pd.concat([
        df_pop[ctx_pop_cols],
        df_hyd[ctx_hyd_cols],
        df_ent[ctx_ent_cols],
        df_dna[ctx_dna_cols],
        df_allo[ctx_allo_cols],
        df_dist[ctx_dist_cols]
    ], axis=1)
    
    df_ctx_qc = pd.DataFrame({
        "ctx_qc_q_ensemble": df_qc["q_ensemble_score"].values,
        "ctx_qc_cv_energy": df_qc["cv_energy"].values,
        "ctx_qc_cv_contact": df_qc["cv_contact"].values,
        "ctx_qc_cv_dna": df_qc["cv_dna"].values,
        "ctx_qc_cv_water": df_qc["cv_water"].values
    })
    
    # Also carry forward Stage 98 baseline context features (e.g. dna_min_distance, burial_frac, etc.)
    s98_ctx_cols = [c for c in df_op98.columns if c.startswith("ctx_")]
    df_s98_ctx = df_op98[s98_ctx_cols].copy()
    
    # 5. Combine Full Master Dataset
    df_master = pd.concat([
        df_meta,
        df_trans,
        df_inter,
        df_ctx_ens,
        df_ctx_qc,
        df_s98_ctx
    ], axis=1)
    
    # Deduplicate columns if any overlap
    df_master = df_master.loc[:, ~df_master.columns.duplicated()]
    
    out_path = "results/stage99/STAGE99_THERMODYNAMIC_OPERATORS.parquet"
    df_master.to_parquet(out_path, index=False)
    
    print(f"\nSuccessfully generated master thermodynamic operators matrix: {df_master.shape}")
    print(f"Saved to {out_path}")
    
    all_trans = [c for c in df_master.columns if c.startswith("trans_delta_") or c.startswith("inter_ens_")]
    all_ctx = [c for c in df_master.columns if c.startswith("ctx_")]
    print(f"Total signed transition features: {len(all_trans)}")
    print(f"Total symmetric context features: {len(all_ctx)}")
    print("=" * 80)

if __name__ == "__main__":
    main()
