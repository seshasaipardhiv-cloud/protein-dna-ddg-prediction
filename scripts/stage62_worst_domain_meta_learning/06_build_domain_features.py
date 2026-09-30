"""
Stage 62 - Script 06: Build Domain Features
Constructs feature representations for the 8 independent domain-generalization experts:
  Expert A: Chemistry-only
  Expert B: Structural-interface
  Expert C: Mutation-transformation
  Expert D: Interaction-change
  Expert E: Experimental-source-robust
  Expert F: Complex-background residual
  Expert G: Pairwise relational representation
  Expert H: Combined low-dimensional invariant representation
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    print("=== Stage 62 - Step 06: Build Domain Features ===")
    
    dev_path = "results/stage62/stage62_aligned_dev.parquet"
    bench_pda_path = "results/stage42/pda_features_bench.parquet"
    
    df_dev = pd.read_parquet(dev_path)
    df_bench = pd.read_parquet(bench_pda_path)
    
    # Define Expert subsets
    cols_A = ['wt_hydropathy', 'mut_hydropathy', 'delta_hydropathy', 'wt_polarity', 'mut_polarity', 
              'delta_polarity', 'wt_volume', 'mut_volume', 'delta_volume', 'wt_charge', 'mut_charge', 
              'delta_charge', 'wt_pI', 'mut_pI', 'delta_pI', 'wt_mw', 'mut_mw', 'delta_mw', 
              'wt_aromatic', 'mut_aromatic', 'delta_aromatic', 'blosum62_score']
              
    cols_B = ['wt_sasa', 'mut_sasa', 'delta_sasa', 'rsa_complex', 'rsa_free', 'delta_asa_binding', 
              'is_buried_complex', 'is_exposed_complex', 'is_interface_buried', 'interface_exclusion', 
              'ss_helix', 'ss_sheet', 'ss_turn', 'ss_coil']
              
    cols_C = ['delta_volume', 'delta_hydropathy', 'delta_charge', 'delta_polarity', 'delta_aromatic', 
              'is_to_alanine', 'is_from_alanine', 'blosum62_score', 'delta_cf_helix', 'delta_cf_sheet']
              
    cols_D = ['total_contacts', 'contact_density', 'contacts_CC', 'contacts_CN', 'contacts_CO', 
              'contacts_NN', 'contacts_NO', 'contacts_OO', 'contacts_CP', 'contacts_NP', 'contacts_OP', 
              'polar_contacts', 'nonpolar_contacts', 'min_dna_distance', 'delta_interface_contacts', 
              'contact_bin_2A', 'contact_bin_3A', 'contact_bin_4A', 'contact_bin_5A', 'contact_bin_8A', 
              'is_direct_contact', 'is_water_mediated', 'is_distal']
              
    cols_E = ['hb_sidechain_wt', 'hb_sidechain_mut', 'delta_hb_sidechain', 'hb_backbone', 'hb_total', 
              'hb_lost', 'hb_gained', 'sc_donors_wt', 'sc_donors_mut', 'delta_donors', 'sc_acceptors_wt', 
              'sc_acceptors_mut', 'delta_acceptors', 'is_hb_disrupted', 'delta_elec_energy', 'delta_vdw_energy']
              
    cols_F = ['raw_severe_clashes', 'relaxed_severe_clashes', 'delta_severe_clashes', 'unfolding_proxy', 
              'total_delta_energy', 'rin_degree', 'rin_closeness', 'rin_betweenness', 'is_network_hub']
              
    def get_features(df):
        XA = df[cols_A].values
        XB = df[cols_B].values
        XC = df[cols_C].values
        XD = df[cols_D].values
        XE = df[cols_E].values
        XF = df[cols_F].values
        
        # Expert G: Pairwise relational cross-terms
        XG = np.column_stack([
            df['delta_charge'].values * df['contact_density'].values,
            (df['delta_volume'].values / 100.0) * (df['wt_sasa'].values / 100.0),
            df['delta_hydropathy'].values * (df['min_dna_distance'].values / 10.0),
            df['delta_aromatic'].values * (df['total_contacts'].values / 10.0),
            (df['blosum62_score'].values / 5.0) * df['contact_density'].values,
            (df['delta_elec_energy'].values / 100.0) * df['delta_charge'].values
        ])
        return XA, XB, XC, XD, XE, XF, XG

    XA_tr, XB_tr, XC_tr, XD_tr, XE_tr, XF_tr, XG_tr = get_features(df_dev)
    XA_te, XB_te, XC_te, XD_te, XE_te, XF_te, XG_te = get_features(df_bench)
    
    # Expert H: Low-dimensional invariant PCA representation across all numeric features
    all_numeric = [c for c in df_bench.columns if df_dev[c].dtype in ['float64', 'int64', 'float32', 'int32'] and df_dev[c].std() > 1e-5]
    scaler_all = StandardScaler()
    X_all_tr = scaler_all.fit_transform(df_dev[all_numeric].values)
    X_all_te = scaler_all.transform(df_bench[all_numeric].values)
    
    pca = PCA(n_components=12, random_state=42)
    XH_tr = pca.fit_transform(X_all_tr)
    XH_te = pca.transform(X_all_te)
    
    # Save dev features
    np.savez_compressed(
        "results/stage62/expert_features_dev.npz",
        XA=XA_tr, XB=XB_tr, XC=XC_tr, XD=XD_tr, XE=XE_tr, XF=XF_tr, XG=XG_tr, XH=XH_tr
    )
    # Save bench features
    np.savez_compressed(
        "results/stage62/expert_features_bench.npz",
        XA=XA_te, XB=XB_te, XC=XC_te, XD=XD_te, XE=XE_te, XF=XF_te, XG=XG_te, XH=XH_te
    )
    print("Saved expert features to expert_features_dev.npz and expert_features_bench.npz")
    print(f"  Expert shapes: A={XA_tr.shape}, B={XB_tr.shape}, C={XC_tr.shape}, D={XD_tr.shape}, "
          f"E={XE_tr.shape}, F={XF_tr.shape}, G={XG_tr.shape}, H={XH_tr.shape}")

if __name__ == "__main__":
    main()
