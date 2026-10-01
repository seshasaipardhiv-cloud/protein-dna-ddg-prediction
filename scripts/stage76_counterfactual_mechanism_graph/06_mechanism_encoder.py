"""
Stage 76 - Script 06: Latent Mechanism Encoder & Posterior Estimation (Axis A)
Computes soft mechanism posteriors across 6 canonical physical mechanisms:
  1. Electrostatic disruption (mech_charge)
  2. Steric packing / cavity (mech_steric)
  3. Hydrogen bonding collapse (mech_hbond)
  4. Core interface desolvation (mech_burial)
  5. Direct DNA contact remodeling (mech_dna)
  6. Backbone / secondary structure strain (mech_backbone)
Outputs:
  results/stage76/STAGE76_MECHANISM_POSTERIORS.csv
  results/stage76/stage76_mechanism_encoder.npz
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.special import softmax

MECHANISM_NAMES = [
    "mech_charge",
    "mech_steric",
    "mech_hbond",
    "mech_burial",
    "mech_dna",
    "mech_backbone"
]

def compute_raw_mechanism_scores(df):
    N = len(df)
    scores = np.zeros((N, len(MECHANISM_NAMES)), dtype=np.float32)
    
    # 1. Charge / Electrostatics
    d_chg = np.abs(df['delta_charge'].fillna(0.0).values)
    d_pi = np.abs(df['delta_pI'].fillna(0.0).values) / 3.0
    d_elec = np.abs(df['delta_elec_energy'].fillna(0.0).values) / 50.0
    scores[:, 0] = d_chg * 1.5 + d_pi + d_elec
    
    # 2. Steric / Volume / Cavity
    d_vol = np.abs(df['delta_volume'].fillna(0.0).values) / 40.0
    d_vdw = np.abs(df['delta_vdw_energy'].fillna(0.0).values) / 100.0
    scores[:, 1] = d_vol + d_vdw
    
    # 3. H-Bond Collapse
    hb_lost = df['hb_lost'].fillna(0.0).values
    hb_dis = df['is_hb_disrupted'].fillna(0.0).values
    d_donors = np.abs(df['delta_donors'].fillna(0.0).values)
    scores[:, 2] = hb_lost * 1.2 + hb_dis * 1.5 + d_donors * 0.8
    
    # 4. Burial / Desolvation
    sasa = df['wt_sasa'].fillna(200.0).values
    d_sasa = np.abs(df['delta_sasa'].fillna(0.0).values) / 100.0
    burial = np.exp(-sasa / 150.0)
    scores[:, 3] = burial * 2.0 + d_sasa
    
    # 5. Direct DNA Contact
    min_dna = np.clip(df['min_dna_distance'].fillna(5.0).values, 1.0, 10.0)
    distal = df['is_distal'].fillna(0.0).values
    cop = df['contacts_OP'].fillna(0.0).values
    scores[:, 4] = (1.0 / min_dna) * (1.0 - distal) * 2.0 + cop * 0.5
    
    # 6. Backbone / Secondary Structure
    cf_h = np.abs(df['delta_cf_helix'].fillna(0.0).values)
    cf_s = np.abs(df['delta_cf_sheet'].fillna(0.0).values)
    clashes = df['delta_severe_clashes'].fillna(0.0).values
    scores[:, 5] = cf_h * 2.0 + cf_s * 2.0 + clashes * 0.5
    
    return scores

def main():
    print("=== Stage 76 - Step 06: Mechanism Encoder & Posterior Estimation ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Dev Mechanism Posteriors
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    raw_dev = compute_raw_mechanism_scores(df_dev)
    
    # Softmax with temperature scaling
    temp = 1.0
    posteriors_dev = softmax(raw_dev / temp, axis=1)
    entropy_dev = -np.sum(posteriors_dev * np.log(posteriors_dev + 1e-8), axis=1)
    
    # 2. Bench Mechanism Posteriors
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    raw_bench = compute_raw_mechanism_scores(df_bench)
    posteriors_bench = softmax(raw_bench / temp, axis=1)
    entropy_bench = -np.sum(posteriors_bench * np.log(posteriors_bench + 1e-8), axis=1)
    
    # 3. Save npz
    out_npz = "results/stage76/stage76_mechanism_encoder.npz"
    np.savez_compressed(
        out_npz,
        posteriors_dev=posteriors_dev,
        entropy_dev=entropy_dev,
        posteriors_bench=posteriors_bench,
        entropy_bench=entropy_bench,
        mechanism_names=np.array(MECHANISM_NAMES)
    )
    print(f"  Saved mechanism encoder arrays to {out_npz}")
    
    # 4. Save STAGE76_MECHANISM_POSTERIORS.csv for benchmark
    df_out = pd.DataFrame(posteriors_bench, columns=MECHANISM_NAMES)
    df_out['entropy'] = entropy_bench
    df_out['primary_mechanism'] = [MECHANISM_NAMES[i] for i in np.argmax(posteriors_bench, axis=1)]
    df_out.insert(0, "mutation_id", df_s75['mutation_id'].values)
    df_out.insert(1, "complex_id", df_s75['complex_id'].values)
    df_out.insert(2, "wild_type", df_s75['wild_type'].values)
    df_out.insert(3, "mutant", df_s75['mutant'].values)
    
    out_csv = "results/stage76/STAGE76_MECHANISM_POSTERIORS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_MECHANISM_POSTERIORS.csv ({len(df_out)} rows)")

if __name__ == "__main__":
    main()
