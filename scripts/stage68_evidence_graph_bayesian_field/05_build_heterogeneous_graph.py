"""
Stage 68 - Script 05: Build Heterogeneous Mutation Graph
Constructs heterogeneous node sets and relational incidence structures:
  - Node types:
      1. Mutation nodes (1,180 dev, 976 bench)
      2. Complex nodes (258 dev, 93 bench)
      3. Mutation-family nodes (grouped by WT->MUT operator classes)
      4. Interface nodes (grouped by contact topology and interface distance)
      5. Interaction-regime nodes (electrostatics, hydrophobic core, DNA groove)
  - Relational edge mappings:
      1. mutation -> complex
      2. mutation -> mutation_family
      3. mutation -> interface_role
      4. mutation -> interaction_regime
Outputs:
  results/stage68/stage68_heterogeneous_graph.npz
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 05: Build Heterogeneous Graph ===")
    
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    df_bm  = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    N_dev = len(df_dev)
    N_bm  = len(df_bm)
    
    cmpx_dev = np.asarray(df_dev['complex_id'].values)
    cmpx_bm  = np.asarray(df_bm['complex_id'].values)
    
    unique_cmpx_dev = np.unique(cmpx_dev)
    unique_cmpx_bm  = np.unique(cmpx_bm)
    
    # Map mutation -> complex index
    cmpx_to_idx_dev = {c: i for i, c in enumerate(unique_cmpx_dev)}
    cmpx_to_idx_bm  = {c: i for i, c in enumerate(unique_cmpx_bm)}
    
    mut_to_cmpx_dev = np.array([cmpx_to_idx_dev[c] for c in cmpx_dev], dtype=np.int32)
    mut_to_cmpx_bm  = np.array([cmpx_to_idx_bm[c] for c in cmpx_bm], dtype=np.int32)
    
    # Mutation-family clustering based on operator and chemical properties
    wt_dev = np.asarray(df_dev['wild_type'].values)
    mut_dev = np.asarray(df_dev['mutant'].values)
    wt_bm = np.asarray(df_bm['wild_type'].values)
    mut_bm = np.asarray(df_bm['mutant'].values)
    
    # Classify into 8 mutation families (e.g. charge change, aromatic, hydrophobic, small-to-large, etc.)
    def get_family_id(w, m):
        pos_aa = {'R', 'K', 'H'}
        neg_aa = {'D', 'E'}
        aro_aa = {'F', 'W', 'Y'}
        ali_aa = {'A', 'V', 'I', 'L', 'M'}
        pol_aa = {'S', 'T', 'N', 'Q', 'C'}
        
        if (w in pos_aa and m in neg_aa) or (w in neg_aa and m in pos_aa):
            return 0 # Charge reversal
        elif (w in pos_aa or w in neg_aa) and (m not in pos_aa and m not in neg_aa):
            return 1 # Charge neutralization
        elif (w not in pos_aa and w not in neg_aa) and (m in pos_aa or m in neg_aa):
            return 2 # Charge introduction
        elif w in aro_aa or m in aro_aa:
            return 3 # Aromatic perturbation
        elif w in ali_aa and m in ali_aa:
            return 4 # Aliphatic/hydrophobic packing
        elif w == 'G' or m == 'G' or w == 'P' or m == 'P':
            return 5 # Backbone / flexibility / proline/glycine
        elif w in pol_aa and m in pol_aa:
            return 6 # Polar hydrogen-bonding
        else:
            return 7 # Other / general mutation
            
    fam_dev = np.array([get_family_id(w, m) for w, m in zip(wt_dev, mut_dev)], dtype=np.int32)
    fam_bm  = np.array([get_family_id(w, m) for w, m in zip(wt_bm, mut_bm)], dtype=np.int32)
    
    # Interface role clustering (k=6 interface micro-environments from phys_feats)
    scaler = StandardScaler()
    phys_dev_s = scaler.fit_transform(tr_feats['phys_feats'])
    phys_bm_s  = scaler.transform(bm_feats['phys_feats'])
    
    kmeans_iface = KMeans(n_clusters=6, random_state=42, n_init=10)
    iface_dev = kmeans_iface.fit_predict(phys_dev_s).astype(np.int32)
    iface_bm  = kmeans_iface.predict(phys_bm_s).astype(np.int32)
    
    # Interaction regime clustering (k=4 regimes from multiscale graph features)
    ms_scaler = StandardScaler()
    ms_dev_s = ms_scaler.fit_transform(tr_feats['multiscale_graph_feats'][:, :64])
    ms_bm_s  = ms_scaler.transform(bm_feats['multiscale_graph_feats'][:, :64])
    
    kmeans_regime = KMeans(n_clusters=4, random_state=42, n_init=10)
    regime_dev = kmeans_regime.fit_predict(ms_dev_s).astype(np.int32)
    regime_bm  = kmeans_regime.predict(ms_bm_s).astype(np.int32)
    
    # Relational one-hot edge matrices
    n_families = 8
    n_iface = 6
    n_regimes = 4
    
    E_fam_dev = np.eye(n_families, dtype=np.float32)[fam_dev]
    E_fam_bm  = np.eye(n_families, dtype=np.float32)[fam_bm]
    
    E_iface_role_dev = np.eye(n_iface, dtype=np.float32)[iface_dev]
    E_iface_role_bm  = np.eye(n_iface, dtype=np.float32)[iface_bm]
    
    E_regime_dev = np.eye(n_regimes, dtype=np.float32)[regime_dev]
    E_regime_bm  = np.eye(n_regimes, dtype=np.float32)[regime_bm]
    
    out_path = "results/stage68/stage68_heterogeneous_graph.npz"
    np.savez_compressed(
        out_path,
        mut_to_cmpx_dev=mut_to_cmpx_dev, mut_to_cmpx_bm=mut_to_cmpx_bm,
        fam_dev=fam_dev, fam_bm=fam_bm,
        iface_dev=iface_dev, iface_bm=iface_bm,
        regime_dev=regime_dev, regime_bm=regime_bm,
        E_fam_dev=E_fam_dev, E_fam_bm=E_fam_bm,
        E_iface_role_dev=E_iface_role_dev, E_iface_role_bm=E_iface_role_bm,
        E_regime_dev=E_regime_dev, E_regime_bm=E_regime_bm,
        n_complexes_dev=len(unique_cmpx_dev),
        n_complexes_bm=len(unique_cmpx_bm)
    )
    print(f"  Heterogeneous graph constructed with 8 families, 6 interface roles, and 4 regimes.")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
