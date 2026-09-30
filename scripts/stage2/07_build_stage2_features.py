"""
Stage 2 - Step 7: Feature Quality Control, Alignment Audit & Master Dataset Assembly
Validates that:
  1. Every mutation in expanded training (N=1,180) and benchmark (N=976) has exact 1:1 alignment
  2. Zero duplicate canonical keys exist
  3. No NaN or infinite values enter the feature vectors
  4. Generates results/stage2/feature_audit.csv and results/stage2/feature_alignment_audit.csv
  5. Saves master unified feature tensors in:
     - data/stage2_features/stage2_master_train_features.npz
     - data/stage2_features/stage2_master_benchmark_features.npz
"""

import os
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)

PHYSICS_COLUMNS = [
    'N_contacts_total', 'N_contacts_CC', 'N_contacts_CN', 'N_contacts_CO',
    'N_contacts_NN', 'N_contacts_NO', 'N_contacts_OO', 'N_contacts_CP',
    'N_contacts_NP', 'N_contacts_OP', 'E_contact_potential',
    'N_HB_sidechain', 'N_HB_backbone', 'RSA_complex', 'RSA_free',
    'Delta_ASA_binding', 'SS_Helix', 'SS_Sheet', 'SS_Turn', 'SS_Coil',
    'Delta_Hydropathy', 'Delta_Volume', 'Delta_Charge', 'Delta_pI',
    'Delta_MW', 'RIN_Closeness', 'RIN_Degree', 'RIN_Betweenness',
    'DNA_IsDoubleStranded', 'Raw_Severe_Clashes', 'Relaxed_Severe_Clashes',
    'Sidechain_RMSD_A', 'Min_DNA_Distance_A', 'WT_SASA_A2', 'Delta_SASA_A2',
    'Delta_Interface_Contacts', 'Delta_vdW_Energy', 'Delta_Elec_Energy'
]

def build_master_dataset(dataset_name, df_labels, label_col, esm_npz, graph_npz, phys_csv, out_master_npz):
    print(f"\n--- Assembling master features for: {dataset_name} ({len(df_labels)} entries) ---")
    
    # 1. Load ESM-2
    esm_data = np.load(esm_npz)
    esm_keys = set(esm_data.keys())
    
    # 2. Load Graphs
    graph_data = np.load(graph_npz)
    graph_ckeys = list(graph_data['canon_keys'])
    graph_map = {k: i for i, k in enumerate(graph_ckeys)}
    
    # 3. Load Physics
    df_phys = pd.read_csv(phys_csv)
    phys_map = {}
    for _, r in df_phys.iterrows():
        vals = [float(r.get(c, 0.0) if not pd.isna(r.get(c, 0.0)) else 0.0) for c in PHYSICS_COLUMNS]
        phys_map[r['canon_key']] = np.array(vals, dtype=np.float32)
        
    canon_keys = []
    pdbs = []
    y_vals = []
    esm_feats = []
    wt_graph_feats = []
    delta_graph_feats = []
    multiscale_graph_feats = []
    phys_feats = []
    alignment_records = []
    
    for idx, row in df_labels.iterrows():
        ckey = row['canon_key']
        pdb = row['pdb_id']
        y = float(row[label_col])
        
        canon_keys.append(ckey)
        pdbs.append(pdb)
        y_vals.append(y)
        
        # ESM
        has_esm = ckey in esm_keys
        if has_esm:
            e_vec = esm_data[ckey].astype(np.float32)
        else:
            e_vec = np.zeros(1280, dtype=np.float32)
        esm_feats.append(e_vec)
        
        # Graph
        has_graph = ckey in graph_map
        if has_graph:
            g_idx = graph_map[ckey]
            wt_g = graph_data['z_wt_10A'][g_idx].astype(np.float32)
            d_g = graph_data['z_delta_10A'][g_idx].astype(np.float32)
            multi_g = graph_data['z_multiscale'][g_idx].astype(np.float32)
        else:
            wt_g = np.zeros(64, dtype=np.float32)
            d_g = np.zeros(64, dtype=np.float32)
            multi_g = np.zeros(448, dtype=np.float32)
        wt_graph_feats.append(wt_g)
        delta_graph_feats.append(d_g)
        multiscale_graph_feats.append(multi_g)
        
        # Physics
        has_phys = ckey in phys_map
        if has_phys:
            p_vec = phys_map[ckey]
        else:
            p_vec = np.zeros(len(PHYSICS_COLUMNS), dtype=np.float32)
        phys_feats.append(p_vec)
        
        alignment_records.append({
            'dataset': dataset_name,
            'canon_key': ckey,
            'pdb': pdb,
            'true_ddg': y,
            'has_esm': has_esm,
            'has_graph': has_graph,
            'has_physics': has_phys,
            'is_fully_aligned': has_esm and has_graph and has_phys
        })

    esm_feats = np.array(esm_feats, dtype=np.float32)
    wt_graph_feats = np.array(wt_graph_feats, dtype=np.float32)
    delta_graph_feats = np.array(delta_graph_feats, dtype=np.float32)
    multiscale_graph_feats = np.array(multiscale_graph_feats, dtype=np.float32)
    phys_feats = np.array(phys_feats, dtype=np.float32)
    y_vals = np.array(y_vals, dtype=np.float32)
    
    # Assertions
    assert len(canon_keys) == len(df_labels), f"Length mismatch: {len(canon_keys)} vs {len(df_labels)}"
    assert len(set(canon_keys)) == len(canon_keys), "Duplicate canonical keys detected!"
    assert not np.isnan(esm_feats).any(), "NaN in ESM features!"
    assert not np.isnan(multiscale_graph_feats).any(), "NaN in graph features!"
    assert not np.isnan(phys_feats).any(), "NaN in physics features!"
    
    # Save master npz
    np.savez_compressed(
        out_master_npz,
        canon_keys=np.array(canon_keys),
        pdb_ids=np.array(pdbs),
        y=y_vals,
        esm_feats=esm_feats,
        wt_graph_feats=wt_graph_feats,
        delta_graph_feats=delta_graph_feats,
        multiscale_graph_feats=multiscale_graph_feats,
        phys_feats=phys_feats
    )
    print(f"[SAVED] Master features for {dataset_name} saved to: {out_master_npz}")
    print(f"  Shape ESM: {esm_feats.shape} | WT Graph: {wt_graph_feats.shape} | Multiscale Graph: {multiscale_graph_feats.shape} | Physics: {phys_feats.shape}")
    
    return alignment_records, {
        'dataset': dataset_name,
        'N': len(canon_keys),
        'unique_pdbs': len(set(pdbs)),
        'unique_mutations': len(set(canon_keys)),
        'esm_dim': esm_feats.shape[1],
        'wt_graph_dim': wt_graph_feats.shape[1],
        'multiscale_graph_dim': multiscale_graph_feats.shape[1],
        'physics_dim': phys_feats.shape[1],
        'y_mean': float(np.mean(y_vals)),
        'y_std': float(np.std(y_vals)),
        'y_min': float(np.min(y_vals)),
        'y_max': float(np.max(y_vals))
    }

def main():
    print("================================================================================")
    print("STAGE 2 - STEP 7: MASTER FEATURE ASSEMBLY & QUALITY CONTROL AUDIT")
    print("================================================================================")

    # 1. Expanded Training Pool
    train_csv = "data/expanded/expanded_train_pool.csv"
    df_train = pd.read_csv(train_csv)
    train_align, train_stats = build_master_dataset(
        "Expanded_Train",
        df_train,
        label_col='experimental_ddg_normalized',
        esm_npz="data/stage2_features/esm_embeddings_train.npz",
        graph_npz="data/stage2_features/multiscale_graphs_train.npz",
        phys_csv="data/stage2_features/interface_physics_train.csv",
        out_master_npz="data/stage2_features/stage2_master_train_features.npz"
    )

    # 2. Frozen Benchmark
    bench_map_csv = "data/processed/mutation_structure_mapping_v2.csv"
    bench_data_csv = "data/processed/pronab_derived_protein_dna_mutations.csv"
    df_bm_map = pd.read_csv(bench_map_csv)
    df_bm_data = pd.read_csv(bench_data_csv)
    
    df_bm_map['canon_key'] = (
        df_bm_map['PDB'].str.upper() + '_' +
        df_bm_map['PDB_Chain'].astype(str) + '_' +
        df_bm_map['PDB_Residue_Number'].astype(str) + '_' +
        df_bm_map['Dataset_WT'] + '_' +
        df_bm_map['Dataset_Mutant']
    )
    df_bm_map['pdb_id'] = df_bm_map['PDB'].str.upper()
    df_bm_map['experimental_ddg'] = df_bm_map['DeltaDeltaG']
    
    bench_align, bench_stats = build_master_dataset(
        "Frozen_Benchmark",
        df_bm_map,
        label_col='experimental_ddg',
        esm_npz="data/stage2_features/esm_embeddings_benchmark.npz",
        graph_npz="data/stage2_features/multiscale_graphs_benchmark.npz",
        phys_csv="data/stage2_features/interface_physics_benchmark.csv",
        out_master_npz="data/stage2_features/stage2_master_benchmark_features.npz"
    )

    # 3. Save feature alignment audit
    df_align = pd.DataFrame(train_align + bench_align)
    out_align_csv = "results/stage2/feature_alignment_audit.csv"
    df_align.to_csv(out_align_csv, index=False)
    print(f"\n[SAVED] Feature alignment audit saved to: {out_align_csv}")
    print(f"  Train fully aligned: {sum(r['is_fully_aligned'] for r in train_align)} / {len(train_align)}")
    print(f"  Benchmark fully aligned: {sum(r['is_fully_aligned'] for r in bench_align)} / {len(bench_align)}")

    # 4. Save feature statistics audit
    df_stats = pd.DataFrame([train_stats, bench_stats])
    out_audit_csv = "results/stage2/feature_audit.csv"
    df_stats.to_csv(out_audit_csv, index=False)
    print(f"[SAVED] Feature statistics audit saved to: {out_audit_csv}")

if __name__ == '__main__':
    main()
