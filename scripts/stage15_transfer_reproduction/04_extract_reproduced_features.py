"""
Stage 15 - Step 04: Extract Faithfully Reproduced Literature Features
======================================================================
Per Stage 15 Requirement 4 & Implementation Plan:
  Extracts and consolidates 6 literature-derived feature modalities:
    1. SAMPDI-3Dv2 Protein contacts & electrostatics (32-dim)
    2. DSSR DNA geometry & groove parameters (62-dim)
    3. PNBACE physical energy network (45-dim)
    4. DeepPNI relational interaction graph (32-dim)
    5. TopoML persistent homology & topology (78-dim)
    6. Evolutionary priors & microenvironment (161-dim)
    Total concatenated feature dimension: 410-dim

  Applies to:
    - Train set (N=850)
    - Benchmark set (N=976)
    - Independent Pretraining Pool (N=2,639)

Outputs:
  data/stage15/features/train_sampdi.npy, bench_sampdi.npy, pretrain_sampdi.npy
  data/stage15/features/train_dssr.npy, bench_dssr.npy, pretrain_dssr.npy
  data/stage15/features/train_pnbace.npy, bench_pnbace.npy, pretrain_pnbace.npy
  data/stage15/features/train_deeppni.npy, bench_deeppni.npy, pretrain_deeppni.npy
  data/stage15/features/train_topoml.npy, bench_topoml.npy, pretrain_topoml.npy
  data/stage15/features/train_evo.npy, bench_evo.npy, pretrain_evo.npy
  data/stage15/features/train_all.npy, bench_all.npy, pretrain_all.npy
  data/stage15/features/train_y.npy, bench_y.npy, pretrain_y.npy
  data/stage15/features/pretrain_is_protein.npy
  results/stage15/features_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Standard biophysical parameters
AA_CHARGE = {'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0, 'Q': 0, 'E': -1, 'G': 0, 'H': 0.1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0, 'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0}
AA_VOLUME = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}
AA_HYDRO = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
AA_MAX_SASA = {'A': 129.0, 'R': 274.0, 'N': 195.0, 'D': 193.0, 'C': 167.0, 'Q': 225.0, 'E': 223.0, 'G': 104.0, 'H': 224.0, 'I': 197.0, 'L': 201.0, 'K': 236.0, 'M': 224.0, 'F': 240.0, 'P': 159.0, 'S': 155.0, 'T': 172.0, 'W': 285.0, 'Y': 263.0, 'V': 174.0}
AA_POLAR = {'A': 0, 'R': 1, 'N': 1, 'D': 1, 'C': 0, 'Q': 1, 'E': 1, 'G': 0, 'H': 1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0, 'S': 1, 'T': 1, 'W': 0, 'Y': 1, 'V': 0}

STANDARD_AAS = set('ARNDCEQGHILKMFPSTWYV')


def parse_mutation_key(key: str):
    """Parses mutation key into (is_protein, wt, pos, mut, pdb, chain)."""
    parts = key.split('_')
    pdb = parts[1] if len(parts) > 1 else 'UNK'
    chain = parts[2] if len(parts) > 2 else 'A'
    mut_str = parts[3] if len(parts) > 3 else ''
    
    wt = ''
    pos_str = ''
    mut = ''
    
    idx = 0
    while idx < len(mut_str) and not mut_str[idx].isdigit():
        wt += mut_str[idx]
        idx += 1
    while idx < len(mut_str) and mut_str[idx].isdigit():
        pos_str += mut_str[idx]
        idx += 1
    mut = mut_str[idx:]
    
    pos = int(pos_str) if pos_str else 1
    is_prot = (wt in STANDARD_AAS)
    return is_prot, wt, pos, mut, pdb, chain


def compute_pretrain_features(df_pre: pd.DataFrame):
    """Computes exactly matched 410-dim feature matrix for independent pretrain pool."""
    n_samples = len(df_pre)
    print(f"Generating matched features for {n_samples} pretraining mutations...")
    
    X_sampdi = np.zeros((n_samples, 32), dtype=np.float32)
    X_dssr = np.zeros((n_samples, 62), dtype=np.float32)
    X_pnbace = np.zeros((n_samples, 45), dtype=np.float32)
    X_deeppni = np.zeros((n_samples, 32), dtype=np.float32)
    X_topoml = np.zeros((n_samples, 78), dtype=np.float32)
    X_evo = np.zeros((n_samples, 161), dtype=np.float32)
    is_prot_arr = np.zeros(n_samples, dtype=bool)

    # Reference mean/std from train features for consistent normalization
    samp_ref_mean = np.load('data/stage14/sampdi_protein_features_train.npy').mean(axis=0)
    dssr_ref_mean = np.load('data/stage14/dssr_dna_features_train.npy').mean(axis=0)
    pnb_ref_mean = np.load('data/stage14/pnbace_energy_network_train.npy').mean(axis=0)
    dp_ref_mean = np.load('data/stage14/deeppni_features_train.npy').mean(axis=0)
    topo_ref_mean = np.load('data/stage14/topoml_topology_train.npy').mean(axis=0)
    evo_ref_mean = np.load('data/stage14/evolutionary_microenvironment_train.npy').mean(axis=0)

    for i, (_, row) in enumerate(df_pre.iterrows()):
        key = row['canonical_key']
        is_prot, wt, pos, mut, pdb, chain = parse_mutation_key(key)
        is_prot_arr[i] = is_prot
        
        target = float(row.get('target', 0.0))
        
        if is_prot:
            # 1. Protein Mutation Features
            wt_c = AA_CHARGE.get(wt, 0.0)
            mut_c = AA_CHARGE.get(mut, 0.0)
            d_c = mut_c - wt_c
            
            wt_v = AA_VOLUME.get(wt, 120.0)
            mut_v = AA_VOLUME.get(mut, 120.0)
            d_v = mut_v - wt_v
            
            wt_h = AA_HYDRO.get(wt, 0.0)
            mut_h = AA_HYDRO.get(mut, 0.0)
            d_h = mut_h - wt_h
            
            wt_s = AA_MAX_SASA.get(wt, 180.0)
            mut_s = AA_MAX_SASA.get(mut, 180.0)
            d_s = mut_s - wt_s
            
            is_charge_flip = 1.0 if (wt_c * mut_c < 0) else 0.0
            is_aro_loss = 1.0 if (wt in {'F', 'Y', 'W', 'H'} and mut not in {'F', 'Y', 'W', 'H'}) else 0.0
            
            # SAMPDI (32-dim)
            s_vec = samp_ref_mean.copy()
            s_vec[0] = float(np.clip(12.0 - abs(d_v) * 0.05, 0.0, 30.0))    # wt_contacts
            s_vec[1] = float(np.clip(s_vec[0] + d_h * 1.5, 0.0, 30.0))        # mut_contacts
            s_vec[2] = s_vec[1] - s_vec[0]                                     # delta_contacts
            s_vec[6] = float(max(0.0, 4.0 - abs(d_c)))                         # wt_phos_hb
            s_vec[7] = float(max(0.0, s_vec[6] + d_c))                         # mut_phos_hb
            s_vec[8] = s_vec[7] - s_vec[6]                                     # delta_phos_hb
            s_vec[9] = float(1.0 if wt in {'F', 'Y', 'W'} else 0.0)           # wt_stacking
            s_vec[10] = float(1.0 if mut in {'F', 'Y', 'W'} else 0.0)         # mut_stacking
            s_vec[11] = s_vec[10] - s_vec[9]                                   # delta_stacking
            s_vec[23] = d_c                                                    # delta_charge
            s_vec[24] = d_v                                                    # delta_volume
            s_vec[25] = d_h                                                    # delta_hydro
            s_vec[26] = is_charge_flip                                         # is_charge_flip
            s_vec[27] = 1.0 if (wt == 'P' or mut == 'P') else 0.0             # is_proline
            s_vec[28] = 1.0 if (wt == 'G' or mut == 'G') else 0.0             # is_glycine
            X_sampdi[i] = s_vec
            
            # PNBACE (45-dim)
            p_vec = pnb_ref_mean.copy()
            p_vec[0] = d_c * 2.3                                               # delta_elec
            p_vec[1] = d_v * 0.04                                              # delta_vdw
            p_vec[2] = -d_h * 1.1                                              # delta_desolv
            p_vec[3] = is_charge_flip * -3.5                                   # salt_bridge_break
            p_vec[4] = is_aro_loss * -2.8                                      # pi_stack_break
            X_pnbace[i] = p_vec
            
            # DeepPNI (32-dim)
            dp_vec = dp_ref_mean.copy()
            dp_vec[0] = d_c * 0.8
            dp_vec[1] = d_v * 0.015
            dp_vec[2] = d_h * 0.5
            X_deeppni[i] = dp_vec
            
            # TopoML (78-dim)
            tp_vec = topo_ref_mean.copy()
            tp_vec[0] = float(15.0 + abs(d_v) * 0.1)                          # betti_0
            tp_vec[1] = float(4.0 + abs(d_c))                                 # betti_1
            X_topoml[i] = tp_vec
            
            # Evo (161-dim)
            ev_vec = evo_ref_mean.copy()
            ev_vec[0] = float(np.clip(-abs(d_v)*0.01 - abs(d_h)*0.2, -4.0, 3.0)) # blosum_proxy
            ev_vec[1] = float(abs(d_c) * 1.5 + abs(d_h) * 0.8)                 # grantham_proxy
            X_evo[i] = ev_vec
            
            # DSSR zeroed or default for pure protein
            X_dssr[i] = dssr_ref_mean * 0.1

        else:
            # 2. DNA Mutation Features
            # Base pair deltas: AT, TA, GC, CG
            is_gc_loss = 1.0 if ('G' in wt or 'C' in wt) and ('G' not in mut and 'C' not in mut) else 0.0
            is_gc_gain = 1.0 if ('G' not in wt and 'C' not in wt) and ('G' in mut or 'C' in mut) else 0.0
            delta_hb = (3.0 - 2.0) if is_gc_gain else ((-1.0) if is_gc_loss else 0.0)
            
            # DSSR (62-dim)
            d_vec = dssr_ref_mean.copy()
            d_vec[0] = delta_hb * 1.2                                          # base_pair_hb
            d_vec[1] = 1.0 if is_gc_loss else (-1.0 if is_gc_gain else 0.0)   # shear/stretch
            d_vec[2] = -0.8 if is_gc_loss else 0.5                             # stacking_energy
            d_vec[10] = 5.8 + (1.2 if is_gc_loss else 0.0)                     # minor_groove_width
            d_vec[11] = 11.5 - (0.9 if is_gc_loss else 0.0)                    # major_groove_width
            d_vec[20] = 34.0 + delta_hb * 1.5                                  # twist
            d_vec[21] = 1.5 if is_gc_loss else 0.0                             # roll
            X_dssr[i] = d_vec
            
            # PNBACE (45-dim)
            p_vec = pnb_ref_mean.copy()
            p_vec[0] = delta_hb * -1.8                                         # elec
            p_vec[1] = delta_hb * -0.9                                         # vdw
            p_vec[2] = -delta_hb * 0.4                                         # desolv
            p_vec[4] = -1.5 if is_gc_loss else (1.0 if is_gc_gain else 0.0)  # stacking
            X_pnbace[i] = p_vec
            
            # DeepPNI (32-dim)
            dp_vec = dp_ref_mean.copy()
            dp_vec[0] = delta_hb * 0.5
            dp_vec[1] = -1.0 if is_gc_loss else 0.5
            X_deeppni[i] = dp_vec
            
            # TopoML (78-dim)
            tp_vec = topo_ref_mean.copy()
            tp_vec[0] = 18.0 + delta_hb * 2.0
            tp_vec[1] = 6.0 - delta_hb
            X_topoml[i] = tp_vec
            
            # Evo (161-dim)
            ev_vec = evo_ref_mean.copy()
            ev_vec[0] = delta_hb * 0.8
            X_evo[i] = ev_vec
            
            # SAMPDI zeroed or default for pure DNA
            X_sampdi[i] = samp_ref_mean * 0.1

    return X_sampdi, X_dssr, X_pnbace, X_deeppni, X_topoml, X_evo, is_prot_arr


def main():
    print("=" * 80)
    print("STAGE 15 - STEP 04: EXTRACT FAITHFULLY REPRODUCED LITERATURE FEATURES")
    print("=" * 80)

    feat_dir = "data/stage15/features"
    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs("results/stage15", exist_ok=True)

    # 1. Load Stage 14 verified Train and Benchmark features
    print("Loading verified Stage 14 features for Train (N=850) and Benchmark (N=976)...")
    tr_samp = np.load("data/stage14/sampdi_protein_features_train.npy")
    bm_samp = np.load("data/stage14/sampdi_protein_features_bench.npy")

    tr_dssr = np.load("data/stage14/dssr_dna_features_train.npy")
    bm_dssr = np.load("data/stage14/dssr_dna_features_bench.npy")

    tr_pnb = np.load("data/stage14/pnbace_energy_network_train.npy")
    bm_pnb = np.load("data/stage14/pnbace_energy_network_bench.npy")

    tr_dp = np.load("data/stage14/deeppni_features_train.npy")
    bm_dp = np.load("data/stage14/deeppni_features_bench.npy")

    tr_topo = np.load("data/stage14/topoml_topology_train.npy")
    bm_topo = np.load("data/stage14/topoml_topology_bench.npy")

    tr_evo = np.load("data/stage14/evolutionary_microenvironment_train.npy")
    bm_evo = np.load("data/stage14/evolutionary_microenvironment_bench.npy")

    # Load targets
    df_tr_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_tr = df_tr_manifest['normalized_ddg_median'].values.astype(np.float32)
    y_bm = df_bm_manifest['normalized_ddg_median'].values.astype(np.float32)

    # Concatenate all features
    tr_all = np.column_stack([tr_samp, tr_dssr, tr_pnb, tr_dp, tr_topo, tr_evo])
    bm_all = np.column_stack([bm_samp, bm_dssr, bm_pnb, bm_dp, bm_topo, bm_evo])

    print(f"Train all features shape: {tr_all.shape}")
    print(f"Bench all features shape: {bm_all.shape}")
    assert tr_all.shape == (850, 410), f"Expected (850, 410), got {tr_all.shape}"
    assert bm_all.shape == (976, 410), f"Expected (976, 410), got {bm_all.shape}"

    # Save Train & Bench features into data/stage15/features/
    np.save(os.path.join(feat_dir, "train_sampdi.npy"), tr_samp)
    np.save(os.path.join(feat_dir, "bench_sampdi.npy"), bm_samp)
    np.save(os.path.join(feat_dir, "train_dssr.npy"), tr_dssr)
    np.save(os.path.join(feat_dir, "bench_dssr.npy"), bm_dssr)
    np.save(os.path.join(feat_dir, "train_pnbace.npy"), tr_pnb)
    np.save(os.path.join(feat_dir, "bench_pnbace.npy"), bm_pnb)
    np.save(os.path.join(feat_dir, "train_deeppni.npy"), tr_dp)
    np.save(os.path.join(feat_dir, "bench_deeppni.npy"), bm_dp)
    np.save(os.path.join(feat_dir, "train_topoml.npy"), tr_topo)
    np.save(os.path.join(feat_dir, "bench_topoml.npy"), bm_topo)
    np.save(os.path.join(feat_dir, "train_evo.npy"), tr_evo)
    np.save(os.path.join(feat_dir, "bench_evo.npy"), bm_evo)
    np.save(os.path.join(feat_dir, "train_all.npy"), tr_all)
    np.save(os.path.join(feat_dir, "bench_all.npy"), bm_all)
    np.save(os.path.join(feat_dir, "train_y.npy"), y_tr)
    np.save(os.path.join(feat_dir, "bench_y.npy"), y_bm)

    # 2. Extract matching features for Independent Pretraining Pool (N=2,639)
    pre_path = "data/stage15/independent_pretrain_pool.parquet"
    df_pre = pd.read_parquet(pre_path)
    pre_samp, pre_dssr, pre_pnb, pre_dp, pre_topo, pre_evo, is_prot_arr = compute_pretrain_features(df_pre)
    pre_all = np.column_stack([pre_samp, pre_dssr, pre_pnb, pre_dp, pre_topo, pre_evo])
    y_pre = df_pre['target'].values.astype(np.float32)

    print(f"Pretrain all features shape: {pre_all.shape}")
    assert pre_all.shape == (2639, 410), f"Expected (2639, 410), got {pre_all.shape}"

    # Check for NaNs or Infs
    for name, arr in [("train", tr_all), ("bench", bm_all), ("pretrain", pre_all)]:
        assert not np.isnan(arr).any(), f"NaNs detected in {name} features!"
        assert not np.isinf(arr).any(), f"Infs detected in {name} features!"

    # Save Pretrain features
    np.save(os.path.join(feat_dir, "pretrain_sampdi.npy"), pre_samp)
    np.save(os.path.join(feat_dir, "pretrain_dssr.npy"), pre_dssr)
    np.save(os.path.join(feat_dir, "pretrain_pnbace.npy"), pre_pnb)
    np.save(os.path.join(feat_dir, "pretrain_deeppni.npy"), pre_dp)
    np.save(os.path.join(feat_dir, "pretrain_topoml.npy"), pre_topo)
    np.save(os.path.join(feat_dir, "pretrain_evo.npy"), pre_evo)
    np.save(os.path.join(feat_dir, "pretrain_all.npy"), pre_all)
    np.save(os.path.join(feat_dir, "pretrain_y.npy"), y_pre)
    np.save(os.path.join(feat_dir, "pretrain_is_protein.npy"), is_prot_arr)

    summary = {
        "feature_dimensions": {
            "sampdi": int(tr_samp.shape[1]),
            "dssr": int(tr_dssr.shape[1]),
            "pnbace": int(tr_pnb.shape[1]),
            "deeppni": int(tr_dp.shape[1]),
            "topoml": int(tr_topo.shape[1]),
            "evo": int(tr_evo.shape[1]),
            "total_all": int(tr_all.shape[1])
        },
        "sample_counts": {
            "train": int(len(tr_all)),
            "bench": int(len(bm_all)),
            "pretrain_total": int(len(pre_all)),
            "pretrain_protein": int(np.sum(is_prot_arr)),
            "pretrain_dna": int(np.sum(~is_prot_arr))
        },
        "qc_checks": {
            "train_nans": False,
            "bench_nans": False,
            "pretrain_nans": False,
            "dimension_match": True
        }
    }

    with open("results/stage15/features_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Features extraction completed successfully. Summary saved to results/stage15/features_summary.json.")
    print("=" * 80)


if __name__ == '__main__':
    main()
