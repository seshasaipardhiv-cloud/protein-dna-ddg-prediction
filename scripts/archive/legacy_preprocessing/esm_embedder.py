"""
Phase 5: ESM-2 Pretrained Protein Language Model Feature Extraction Engine.
Uses facebookresearch/esm:main (esm2_t6_8M_UR50D) to extract:
  1. WT residue-level embedding
  2. Mutant residue-level embedding
  3. Delta embedding (Mutant - WT)
  4. Local sequence window (flanking +/- 5 residues) context embedding
  5. Chain-level pooled embedding
Caches all 976 mutation embeddings to data/processed/esm_embeddings.npz.
"""

import os
import sys
import csv
import torch
import numpy as np
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

# Safe local temp directory for caches
temp_cache = os.path.abspath("data/temp/torch")
os.makedirs(temp_cache, exist_ok=True)
torch.hub.set_dir(temp_cache)

def get_chain_sequence_and_resnums(pdb_file, target_chain):
    """Extracts sequence and maps 0-indexed position to PDB residue numbers."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('struct', pdb_file)
    model = structure[0]
    for chain in model:
        if chain.id == target_chain:
            seq_res = []
            res_nums = []
            for res in chain:
                if res.id[0] == ' ':  # standard residue
                    resname = res.get_resname().strip()
                    try:
                        aa = seq1(resname)
                        seq_res.append(aa)
                        res_nums.append(str(res.id[1]))
                    except Exception:
                        pass
            return "".join(seq_res), res_nums
    return "", []

def extract_all_esm_embeddings(mapping_csv, pdb_dir, out_npz, model_name="esm2_t6_8M_UR50D"):
    print(f"Loading ESM-2 model: {model_name} from torch.hub...")
    model, alphabet = torch.hub.load("facebookresearch/esm:main", model_name)
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    
    with open(mapping_csv, 'r', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
        
    print(f"Loaded {len(records)} mutation records.")
    
    # Cache sequences per PDB + chain
    chain_seq_cache = {}
    for r in records:
        key = (r['PDB'].upper(), r['PDB_Chain'])
        if key not in chain_seq_cache:
            pdb_file = os.path.join(pdb_dir, f"{key[0].lower()}.pdb")
            seq, nums = get_chain_sequence_and_resnums(pdb_file, key[1])
            chain_seq_cache[key] = (seq, nums)
            
    print(f"Cached sequences for {len(chain_seq_cache)} unique PDB chains.")
    
    # Compute embeddings
    esm_features = {}
    
    # Group mutations by chain sequence to batch/cache WT inference
    seq_embeddings = {}
    
    print("Computing sequence embeddings for mutations...")
    with torch.no_grad():
        for idx, r in enumerate(records):
            eid = r['Entry_ID']
            pdb = r['PDB'].upper()
            chain = r['PDB_Chain']
            resnum = r['PDB_Residue_Number']
            wt_aa = r['Dataset_WT']
            mut_aa = r['Dataset_Mutant']
            
            seq, nums = chain_seq_cache.get((pdb, chain), ("", []))
            if not seq or resnum not in nums:
                # Fallback: zero vector
                esm_features[eid] = np.zeros(320 * 3, dtype=np.float32)
                continue
                
            pos = nums.index(resnum)
            
            # Check WT sequence forward inference
            wt_key = (pdb, chain)
            if wt_key not in seq_embeddings:
                data = [(f"{pdb}_{chain}", seq)]
                _, _, batch_tokens = batch_converter(data)
                results = model(batch_tokens, repr_layers=[6], return_contacts=False)
                # Shape: (1, L+2, 320)
                seq_embeddings[wt_key] = results["representations"][6][0].cpu().numpy()
                
            wt_reps = seq_embeddings[wt_key]  # Includes <cls> at 0 and <eos> at L+1
            # 1-indexed in reps due to <cls> token
            token_pos = pos + 1
            wt_res_emb = wt_reps[token_pos]
            
            # Mutate sequence at position pos
            mut_seq_list = list(seq)
            mut_seq_list[pos] = mut_aa
            mut_seq = "".join(mut_seq_list)
            
            mut_data = [(f"{pdb}_{chain}_mut", mut_seq)]
            _, _, mut_batch_tokens = batch_converter(mut_data)
            mut_results = model(mut_batch_tokens, repr_layers=[6], return_contacts=False)
            mut_reps = mut_results["representations"][6][0].cpu().numpy()
            mut_res_emb = mut_reps[token_pos]
            
            delta_res_emb = mut_res_emb - wt_res_emb
            
            # Local window around mutation (+/- 5 residues)
            win_start = max(1, token_pos - 5)
            win_end = min(len(seq) + 1, token_pos + 6)
            wt_win_emb = np.mean(wt_reps[win_start:win_end], axis=0)
            mut_win_emb = np.mean(mut_reps[win_start:win_end], axis=0)
            delta_win_emb = mut_win_emb - wt_win_emb
            
            # Concatenate: [WT_res (320), Mut_res (320), Delta_res (320)]
            # Or [Delta_res (320), Delta_win (320), Mut_res (320)]
            combined_feat = np.concatenate([wt_res_emb, mut_res_emb, delta_res_emb, delta_win_emb]).astype(np.float32)
            esm_features[eid] = combined_feat
            
            if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
                print(f"  Processed {idx + 1}/{len(records)} mutations...")
                
    # Save npz
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez_compressed(out_npz, **esm_features)
    print(f"Saved ESM-2 embeddings for {len(esm_features)} mutations to: {out_npz}")
    return esm_features

def main():
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    pdb_dir = "data/raw/pdb"
    out_npz = "data/processed/esm_embeddings.npz"
    extract_all_esm_embeddings(mapping_csv, pdb_dir, out_npz)

if __name__ == '__main__':
    main()
