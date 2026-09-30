"""
Stage 67 - Script 15: Structural Complex Latent State & Adaptive Fusion
Constructs the dominant structural complex state:
  C_j^structure = Enc(G_j^WT, G_j^interface, D_j, P_j)
and fuses it with the secondary label-free mutation-set context:
  C_j^final = alpha * C_j^structure + (1 - alpha) * C_j^set
Ensures physical structural state dominates (75% structure, 25% set context)
to eliminate the Stage 66 singleton-complex context bottleneck.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 15: Structural Complex Latent State ===")

    # Load Stage 66 registry and aligned dev data
    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")

    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")

    # Group by complex to compute physical structural properties per complex
    dev_df['complex_id_str'] = dev_df['complex_id'].astype(str)
    bench_df['complex_id_str'] = bench_df['complex_id'].astype(str)

    # 1. Structural features aggregated by complex:
    # Interface size, mean contact potential, mean DNA distance, clash severity
    struct_cols = ['N_contacts_total', 'E_contact_potential', 'RSA_complex', 'Min_DNA_Distance_A',
                   'RIN_Degree', 'Raw_Severe_Clashes', 'DNA_IsDoubleStranded']

    phys_tr['complex_id_str'] = dev_df['complex_id_str'].values
    phys_bm['complex_id_str'] = bench_df['complex_id_str'].values

    # Complex structural profiles
    cmpx_profile_tr = phys_tr.groupby('complex_id_str')[struct_cols].mean().to_dict('index')
    cmpx_profile_bm = phys_bm.groupby('complex_id_str')[struct_cols].mean().to_dict('index')

    C_struct_tr = np.array([[cmpx_profile_tr[cid][c] for c in struct_cols] for cid in dev_df['complex_id_str']])
    C_struct_bm = np.array([[cmpx_profile_bm[cid][c] for c in struct_cols] for cid in bench_df['complex_id_str']])

    scaler_struct = StandardScaler()
    C_struct_tr_s = scaler_struct.fit_transform(C_struct_tr)
    C_struct_bm_s = scaler_struct.transform(C_struct_bm)

    # 2. Secondary transductive mutation-set context from Stage 66
    ctx66 = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    C_set_tr = ctx66['c_dev'][:, :7] # Match dimension
    C_set_bm = ctx66['c_bench'][:, :7]

    # 3. Gated Fusion: 75% structural state, 25% transductive set context
    ALPHA_STRUCT = 0.75
    C_final_tr = ALPHA_STRUCT * C_struct_tr_s + (1.0 - ALPHA_STRUCT) * C_set_tr
    C_final_bm = ALPHA_STRUCT * C_struct_bm_s + (1.0 - ALPHA_STRUCT) * C_set_bm

    scaler_final = StandardScaler()
    C_final_tr_s = scaler_final.fit_transform(C_final_tr)
    C_final_bm_s = scaler_final.transform(C_final_bm)

    out_path = "results/stage67/stage67_structural_complex_latent.npz"
    np.savez_compressed(
        out_path,
        c_final_dev=C_final_tr_s,
        c_final_bm=C_final_bm_s,
        c_struct_dev=C_struct_tr_s,
        c_struct_bm=C_struct_bm_s
    )

    print(f"  Structural Complex Latent C_j: {C_final_tr_s.shape} (dev), {C_final_bm_s.shape} (bench)")
    print(f"  Saved structural complex latent states to {out_path}")

if __name__ == "__main__":
    main()
