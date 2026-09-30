"""
Stage 2 - Step 3: ESM-2 Pretrained Protein Language Model Feature Extraction Engine.
Uses facebookresearch/esm:main (esm2_t6_8M_UR50D) to extract:
  1. WT residue-level embedding (320-dim, layer 6)
  2. Mutant residue-level embedding (320-dim, layer 6)
  3. Delta residue embedding (Mutant - WT, 320-dim)
  4. Local sequence window (flanking +/- 5 residues) delta embedding (320-dim)
  Total: 1280-dim representation per mutation.

Processes:
  - 1,180 expanded training pool mutations -> data/stage2_features/esm_embeddings_train.npz
  - 976 frozen benchmark mutations -> data/stage2_features/esm_embeddings_benchmark.npz
  - Generates results/stage2/esm_mapping_audit.csv
"""

import os
import sys
import csv
import torch
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

sys.stdout.reconfigure(line_buffering=True)

# Point torch hub to local cache
temp_cache = os.path.abspath("data/temp/torch")
os.makedirs(temp_cache, exist_ok=True)
torch.hub.set_dir(temp_cache)

def get_chain_sequence_and_resnums(pdb_file, target_chain):
    """Extracts sequence and maps 0-indexed position to PDB residue numbers."""
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure('struct', pdb_file)
    except Exception as e:
        return "", [], []
        
    model = structure[0]
    for chain in model:
        if chain.id == target_chain:
            seq_res = []
            res_nums = []
            res_objs = []
            for res in chain:
                if res.id[0] == ' ':  # standard residue
                    resname = res.get_resname().strip()
                    try:
                        aa = seq1(resname)
                        seq_res.append(aa)
                        res_nums.append(str(res.id[1]))
                        res_objs.append((str(res.id[1]), aa))
                    except Exception:
                        pass
            return "".join(seq_res), res_nums, res_objs
    return "", [], []

def extract_esm_for_dataset(df_records, pdb_dir, model, batch_converter, dataset_name):
    print(f"\n--- Extracting ESM-2 for {dataset_name} ({len(df_records)} mutations) ---")
    
    # Pre-parse chain sequences
    chain_cache = {}
    unique_chains = set()
    for _, r in df_records.iterrows():
        unique_chains.add((r['pdb'].upper(), str(r['chain'])))
        
    print(f"Unique chains to load: {len(unique_chains)}")
    for pdb, chain in unique_chains:
        pdb_file = os.path.join(pdb_dir, f"{pdb.lower()}.pdb")
        if not os.path.exists(pdb_file):
            # Try upper case
            pdb_file = os.path.join(pdb_dir, f"{pdb.upper()}.pdb")
        if os.path.exists(pdb_file):
            seq, nums, objs = get_chain_sequence_and_resnums(pdb_file, chain)
            chain_cache[(pdb, chain)] = (seq, nums, objs)
        else:
            chain_cache[(pdb, chain)] = ("", [], [])

    # Cache WT forward passes
    wt_reps_cache = {}
    with torch.no_grad():
        for (pdb, chain), (seq, nums, _) in chain_cache.items():
            if seq and len(seq) > 0:
                data = [(f"{pdb}_{chain}", seq)]
                _, _, batch_tokens = batch_converter(data)
                # Cap sequence length if extremely long to avoid CPU OOM
                if batch_tokens.shape[1] > 1024:
                    batch_tokens = batch_tokens[:, :1024]
                results = model(batch_tokens, repr_layers=[6], return_contacts=False)
                wt_reps_cache[(pdb, chain)] = results["representations"][6][0].cpu().numpy()

    embeddings = {}
    audit_rows = []
    
    with torch.no_grad():
        for idx, r in df_records.iterrows():
            canon_key = r['canon_key']
            pdb = r['pdb'].upper()
            chain = str(r['chain'])
            resnum = str(r['resnum'])
            wt_aa = r['wt_aa']
            mut_aa = r['mut_aa']
            
            seq, nums, objs = chain_cache.get((pdb, chain), ("", [], []))
            wt_reps = wt_reps_cache.get((pdb, chain), None)
            
            if not seq or resnum not in nums or wt_reps is None:
                # Handle missing residue / structure
                embeddings[canon_key] = np.zeros(320 * 4, dtype=np.float32)
                audit_rows.append({
                    'canon_key': canon_key,
                    'dataset': dataset_name,
                    'pdb': pdb,
                    'chain': chain,
                    'resnum': resnum,
                    'wt_aa': wt_aa,
                    'mut_aa': mut_aa,
                    'pdb_wt_aa': 'MISSING',
                    'match_flag': 'FAIL_RESIDUE_NOT_FOUND',
                    'seq_len': len(seq),
                    'embedding_dim': 1280
                })
                continue
                
            pos = nums.index(resnum)
            pdb_wt = seq[pos] if pos < len(seq) else 'UNK'
            is_match = (pdb_wt == wt_aa)
            
            token_pos = pos + 1
            if token_pos >= wt_reps.shape[0]:
                token_pos = wt_reps.shape[0] - 1
                
            wt_res_emb = wt_reps[token_pos]
            
            # Mutate sequence at pos
            mut_seq_list = list(seq)
            if pos < len(mut_seq_list):
                mut_seq_list[pos] = mut_aa
            mut_seq = "".join(mut_seq_list)
            
            mut_data = [(f"{pdb}_{chain}_mut", mut_seq)]
            _, _, mut_batch_tokens = batch_converter(mut_data)
            if mut_batch_tokens.shape[1] > 1024:
                mut_batch_tokens = mut_batch_tokens[:, :1024]
            mut_results = model(mut_batch_tokens, repr_layers=[6], return_contacts=False)
            mut_reps = mut_results["representations"][6][0].cpu().numpy()
            
            if token_pos >= mut_reps.shape[0]:
                token_pos = mut_reps.shape[0] - 1
            mut_res_emb = mut_reps[token_pos]
            
            delta_res_emb = mut_res_emb - wt_res_emb
            
            # Local sequence window (+/- 5 residues)
            win_start = max(1, token_pos - 5)
            win_end = min(len(seq) + 1, token_pos + 6)
            wt_win_emb = np.mean(wt_reps[win_start:win_end], axis=0)
            mut_win_emb = np.mean(mut_reps[win_start:win_end], axis=0)
            delta_win_emb = mut_win_emb - wt_win_emb
            
            combined_feat = np.concatenate([wt_res_emb, mut_res_emb, delta_res_emb, delta_win_emb]).astype(np.float32)
            embeddings[canon_key] = combined_feat
            
            audit_rows.append({
                'canon_key': canon_key,
                'dataset': dataset_name,
                'pdb': pdb,
                'chain': chain,
                'resnum': resnum,
                'wt_aa': wt_aa,
                'mut_aa': mut_aa,
                'pdb_wt_aa': pdb_wt,
                'match_flag': 'MATCH' if is_match else 'WT_MISMATCH',
                'seq_len': len(seq),
                'embedding_dim': len(combined_feat)
            })
            
            if (idx + 1) % 200 == 0 or (idx + 1) == len(df_records):
                print(f"  [{dataset_name}] Processed {idx + 1}/{len(df_records)} mutations...")

    return embeddings, audit_rows

def main():
    print("================================================================================")
    print("STAGE 2 - STEP 3: ESM-2 MULTI-MODAL SEQUENCE EMBEDDING EXTRACTION")
    print("================================================================================")
    
    # Load cached ESM-2 model
    print("Loading ESM-2 (esm2_t6_8M_UR50D) from cache...")
    model, alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t6_8M_UR50D")
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    
    # 1. Expanded training pool
    train_csv = "data/expanded/expanded_train_pool.csv"
    train_pdb_dir = "data/raw/expanded_pdbs"
    df_train_raw = pd.read_csv(train_csv)
    
    df_train = pd.DataFrame({
        'canon_key': df_train_raw['canon_key'],
        'pdb': df_train_raw['pdb_id'],
        'chain': df_train_raw['protein_chain'],
        'resnum': df_train_raw['residue_position'],
        'wt_aa': df_train_raw['wild_type'],
        'mut_aa': df_train_raw['mutant']
    })
    
    train_embs, train_audit = extract_esm_for_dataset(df_train, train_pdb_dir, model, batch_converter, "Expanded_Train")
    out_train_npz = "data/stage2_features/esm_embeddings_train.npz"
    np.savez_compressed(out_train_npz, **train_embs)
    print(f"Saved expanded training ESM-2 embeddings ({len(train_embs)}) to: {out_train_npz}")
    
    # 2. Frozen benchmark
    bench_map_csv = "data/processed/mutation_structure_mapping_v2.csv"
    bench_pdb_dir = "data/raw/pdb"
    df_bench_raw = pd.read_csv(bench_map_csv)
    
    df_bench_raw['canon_key'] = (
        df_bench_raw['PDB'].str.upper() + '_' +
        df_bench_raw['PDB_Chain'].astype(str) + '_' +
        df_bench_raw['PDB_Residue_Number'].astype(str) + '_' +
        df_bench_raw['Dataset_WT'] + '_' +
        df_bench_raw['Dataset_Mutant']
    )
    
    df_bench = pd.DataFrame({
        'canon_key': df_bench_raw['canon_key'],
        'pdb': df_bench_raw['PDB'],
        'chain': df_bench_raw['PDB_Chain'],
        'resnum': df_bench_raw['PDB_Residue_Number'],
        'wt_aa': df_bench_raw['Dataset_WT'],
        'mut_aa': df_bench_raw['Dataset_Mutant']
    })
    
    bench_embs, bench_audit = extract_esm_for_dataset(df_bench, bench_pdb_dir, model, batch_converter, "Frozen_Benchmark")
    out_bench_npz = "data/stage2_features/esm_embeddings_benchmark.npz"
    np.savez_compressed(out_bench_npz, **bench_embs)
    print(f"Saved frozen benchmark ESM-2 embeddings ({len(bench_embs)}) to: {out_bench_npz}")
    
    # Save combined mapping audit
    all_audit = pd.DataFrame(train_audit + bench_audit)
    out_audit_csv = "results/stage2/esm_mapping_audit.csv"
    all_audit.to_csv(out_audit_csv, index=False)
    print(f"Saved ESM mapping audit to: {out_audit_csv}")
    
    # Report summary stats
    print("\nESM-2 Extraction Summary:")
    print(f"  Training count: {len(train_embs)} | Matches: {(all_audit[all_audit['dataset']=='Expanded_Train']['match_flag']=='MATCH').sum()}")
    print(f"  Benchmark count: {len(bench_embs)} | Matches: {(all_audit[all_audit['dataset']=='Frozen_Benchmark']['match_flag']=='MATCH').sum()}")

if __name__ == '__main__':
    main()
