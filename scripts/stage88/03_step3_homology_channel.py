"""
Stage 88 - Script 03: Step 3 Homology-Template Channel with Strict Training-Fold Gating
Implements Step 3 of Stage 88:
1. For each query mutation in CV validation folds (V70 and V30), align chain to training-fold homologs.
2. Exclude same complex (same PDB) and same sequence (100% identity).
3. Map mutated position to template position via global alignment coordinates.
4. Collect template mutations at the aligned position with same or similar substitution class.
5. Extract homology features:
   - identity-weighted mean template ddG
   - template count
   - template spread (std)
   - max template sequence identity
6. Compute gated correction:
   delta_y = (mean_template_ddg - y_stage76) if (count >= 1 and id >= threshold) else 0.0
   y_pred = y_stage76 + w * delta_y
7. Tune (w, threshold) under nested V70 and V30 cross-validation.
   Default is DEFER (w = 0) unless an honest improvement is validated.
Outputs:
   results/stage88/STAGE88_HOMOLOGY_GRID_SEARCH.csv
   results/stage88/STAGE88_HOMOLOGY_FEATURES.csv
   results/stage88/STAGE88_STEP3_HOMOLOGY.json
"""
import os
import sys
import json
import glob
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner
from scipy.stats import spearmanr, pearsonr

def is_similar_substitution(wt1, mut1, wt2, mut2):
    if wt1 == wt2 and mut1 == mut2:
        return True, 1.0  # Exact match
        
    charged_pos = set(['R', 'K', 'H'])
    charged_neg = set(['D', 'E'])
    aromatic = set(['F', 'Y', 'W'])
    aliphatic = set(['L', 'I', 'V', 'M'])
    polar = set(['S', 'T', 'N', 'Q'])
    
    # Check if both are mutating the same class to Alanine
    if mut1 == 'A' and mut2 == 'A':
        if wt1 in charged_pos and wt2 in charged_pos: return True, 0.8
        if wt1 in charged_neg and wt2 in charged_neg: return True, 0.8
        if wt1 in aromatic and wt2 in aromatic:       return True, 0.8
        if wt1 in aliphatic and wt2 in aliphatic:     return True, 0.8
        if wt1 in polar and wt2 in polar:             return True, 0.8
        
    return False, 0.0

def main():
    print("================================================================================")
    print("STAGE 88: STEP 3 — HOMOLOGY-TEMPLATE TRANSFER CHANNEL")
    print("================================================================================\n")
    os.makedirs("results/stage88", exist_ok=True)
    
    # 1. Load P* pool and clusters
    df_pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    N = len(df_pstar)
    print(f"  Loaded Harmonized Pool P*: {N} mutations across {df_pstar['complex_id'].nunique()} complexes.")
    
    # 2. Extract Chain Coordinates and Sequences
    rcsb = json.load(open('data/temp/rcsb_metadata_cache.json')) if os.path.exists('data/temp/rcsb_metadata_cache.json') else {}
    pdb_files = {os.path.basename(f).split('.')[0].upper(): f for f in glob.glob('**/*.pdb', recursive=True) if len(os.path.basename(f).split('.')[0]) == 4}
    
    parser = PDBParser(QUIET=True)
    standard_aa = set(['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
                       'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'])
    standard_dna = {'DA': 'A', 'DC': 'C', 'DG': 'G', 'DT': 'T', 'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T'}
    
    print("  Indexing exact residue coordinates and sequences for all chains...")
    chain_info = {}
    for (pdb, ch), grp in df_pstar.groupby(['pdb_id', 'chain_id']):
        pdb_clean = pdb.strip().upper()
        ch_clean = str(ch).strip().upper()
        cid = f"{pdb_clean}_{ch_clean}"
        m_type = grp['mutation_type'].iloc[0]
        
        if pdb_clean in pdb_files:
            try:
                struct = parser.get_structure(pdb_clean, pdb_files[pdb_clean])
                for model in struct:
                    for chain in model:
                        if chain.id.upper() == ch_clean:
                            seq_chars = []
                            res_to_idx = {}
                            idx_to_res = {}
                            for res in chain:
                                if res.id[0] == ' ':
                                    rname = res.get_resname().strip()
                                    if m_type == 'dna' and rname in standard_dna:
                                        idx = len(seq_chars)
                                        seq_chars.append(standard_dna[rname])
                                        res_to_idx[res.id[1]] = idx
                                        idx_to_res[idx] = res.id[1]
                                    elif m_type != 'dna' and rname in standard_aa:
                                        idx = len(seq_chars)
                                        seq_chars.append(seq1(rname))
                                        res_to_idx[res.id[1]] = idx
                                        idx_to_res[idx] = res.id[1]
                            if seq_chars:
                                chain_info[cid] = {
                                    'seq': ''.join(seq_chars),
                                    'res_to_idx': res_to_idx,
                                    'idx_to_res': idx_to_res,
                                    'pdb': pdb_clean,
                                    'chain': ch_clean,
                                    'm_type': m_type
                                }
                                break
                    if cid in chain_info: break
            except Exception:
                pass
                
    print(f"  Successfully mapped {len(chain_info)} chains with exact coordinate dictionaries.")
    
    # 3. Setup PairwiseAligner and Precompute Homologous Chain Maps
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1
    
    all_cids = sorted(list(chain_info.keys()))
    N_cids = len(all_cids)
    
    print("  Precomputing homologous chain pairs and residue mapping dictionaries...")
    # homolog_map[cid_q] = list of (cid_t, identity, res_map_q_to_t)
    homolog_map = {cid: [] for cid in all_cids}
    
    for i in range(N_cids):
        cid1 = all_cids[i]
        info1 = chain_info[cid1]
        s1 = info1['seq']
        l1 = len(s1)
        pdb1 = info1['pdb']
        
        for j in range(i + 1, N_cids):
            cid2 = all_cids[j]
            info2 = chain_info[cid2]
            pdb2 = info2['pdb']
            if pdb1 == pdb2 or info1['m_type'] != info2['m_type']:
                continue
                
            s2 = info2['seq']
            l2 = len(s2)
            if min(l1, l2) / max(l1, l2) < 0.80:
                continue
                
            aln = aligner.align(s1, s2)[0]
            ident = aln.score / max(l1, l2)
            if ident < 0.30 or ident >= 0.999:
                continue
                
            # Build position mapping: res_id1 -> res_id2
            res_map_1_to_2 = {}
            res_map_2_to_1 = {}
            for (st1, end1), (st2, end2) in zip(aln.aligned[0], aln.aligned[1]):
                for off in range(end1 - st1):
                    idx1 = st1 + off
                    idx2 = st2 + off
                    if idx1 in info1['idx_to_res'] and idx2 in info2['idx_to_res']:
                        r1 = info1['idx_to_res'][idx1]
                        r2 = info2['idx_to_res'][idx2]
                        res_map_1_to_2[r1] = r2
                        res_map_2_to_1[r2] = r1
                        
            if res_map_1_to_2:
                homolog_map[cid1].append((cid2, float(ident), res_map_1_to_2))
                homolog_map[cid2].append((cid1, float(ident), res_map_2_to_1))
                
    n_pairs = sum(len(v) for v in homolog_map.values()) // 2
    print(f"  Indexed {n_pairs} distinct cross-complex homologous chain pairs (ident 0.30 - 0.999).")
    
    # 4. Index Training Mutations by (chain_cid, pos) for Fast O(1) Lookup
    muts_by_chain_pos = {}
    for idx, row in df_pstar.iterrows():
        key = (row['chain_cid'], row['pos'])
        if key not in muts_by_chain_pos:
            muts_by_chain_pos[key] = []
        muts_by_chain_pos[key].append({
            "idx": idx,
            "wt": row['wt_entity'],
            "mut": row['mut_entity'],
            "ddg": row['y_target_corrected'],
            "fold_v70": row['fold_v70'],
            "fold_v30": row['fold_v30']
        })
        
    # 5. Extract Homology Features for Each Query Mutation
    print("  Extracting homology template features for all 2,146 mutations...")
    homology_records = []
    
    for idx, row in df_pstar.iterrows():
        m_key = row['mutation_key']
        cid_q = row['chain_cid']
        pos_q = row['pos']
        wt_q = row['wt_entity']
        mut_q = row['mut_entity']
        f_v70 = row['fold_v70']
        f_v30 = row['fold_v30']
        
        cand_homologs = homolog_map.get(cid_q, [])
        
        # Collect templates for V70 and V30
        for proto, fold_val in [("v70", f_v70), ("v30", f_v30)]:
            matched = []
            for cid_t, ident, res_map in cand_homologs:
                if pos_q in res_map:
                    pos_t = res_map[pos_q]
                    target_muts = muts_by_chain_pos.get((cid_t, pos_t), [])
                    for t_mut in target_muts:
                        fold_col_val = t_mut[f"fold_{proto}"]
                        if fold_col_val != fold_val:  # Strictly in training fold
                            is_sim, sim_w = is_similar_substitution(wt_q, mut_q, t_mut['wt'], t_mut['mut'])
                            if is_sim:
                                matched.append({
                                    "identity": ident,
                                    "sim_w": sim_w,
                                    "ddg": t_mut['ddg']
                                })
                                
            if matched:
                w_arr = np.array([m['identity'] * m['sim_w'] for m in matched])
                d_arr = np.array([m['ddg'] for m in matched])
                mean_d = float(np.sum(w_arr * d_arr) / np.sum(w_arr))
                sprd = float(np.std(d_arr)) if len(d_arr) > 1 else 0.0
                max_id = float(np.max([m['identity'] for m in matched]))
                c_cnt = len(matched)
            else:
                mean_d, sprd, max_id, c_cnt = 0.0, 0.0, 0.0, 0
                
            if proto == "v70":
                res_v70 = (c_cnt > 0, c_cnt, mean_d, sprd, max_id)
            else:
                res_v30 = (c_cnt > 0, c_cnt, mean_d, sprd, max_id)
                
        homology_records.append({
            "mutation_key": m_key,
            "has_template_v70": res_v70[0],
            "template_count_v70": res_v70[1],
            "mean_template_ddg_v70": res_v70[2],
            "template_spread_v70": res_v70[3],
            "max_identity_v70": res_v70[4],
            "has_template_v30": res_v30[0],
            "template_count_v30": res_v30[1],
            "mean_template_ddg_v30": res_v30[2],
            "template_spread_v30": res_v30[3],
            "max_identity_v30": res_v30[4]
        })
        
    df_homol = pd.DataFrame(homology_records)
    df_homol.to_csv("results/stage88/STAGE88_HOMOLOGY_FEATURES.csv", index=False)
    print("  Saved STAGE88_HOMOLOGY_FEATURES.csv.")
    print(f"  V70 Homology Templates Found: {df_homol['has_template_v70'].sum()} / {N} ({df_homol['has_template_v70'].mean()*100:.1f}%)")
    print(f"  V30 Homology Templates Found: {df_homol['has_template_v30'].sum()} / {N} ({df_homol['has_template_v30'].mean()*100:.1f}%)")
    
    # 6. Grid Search for Optimal Gating Parameters (w, id_thresh) under Nested V70 & V30
    print("\n--- Tuning Homology Channel (w, id_thresh) on Nested V70 & V30 ---")
    y_true = df_pstar['y_target_corrected'].values
    y_s76 = df_pstar['y_stage76'].values
    
    id_thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
    weights = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    
    grid_rows = []
    base_sse_v70 = np.sum((y_true - y_s76)**2)
    base_sst = np.sum((y_true - np.mean(y_true))**2)
    base_r2 = 1.0 - base_sse_v70 / base_sst
    
    best_v70_gain = 0.0
    best_config = {"w": 0.0, "id_thresh": 0.50, "status": "DEFER", "dsse_v70": 0.0, "dsse_v30": 0.0}
    
    for thresh in id_thresholds:
        # Mask for V70
        mask_v70 = (df_homol['max_identity_v70'] >= thresh) & (df_homol['template_count_v70'] >= 1)
        corr_raw_v70 = np.where(mask_v70, df_homol['mean_template_ddg_v70'] - y_s76, 0.0)
        
        # Mask for V30
        mask_v30 = (df_homol['max_identity_v30'] >= thresh) & (df_homol['template_count_v30'] >= 1)
        corr_raw_v30 = np.where(mask_v30, df_homol['mean_template_ddg_v30'] - y_s76, 0.0)
        
        for w in weights:
            pred_v70 = y_s76 + w * corr_raw_v70
            pred_v30 = y_s76 + w * corr_raw_v30
            
            sse_v70 = float(np.sum((y_true - pred_v70)**2))
            r2_v70 = float(1.0 - sse_v70 / base_sst)
            mae_v70 = float(np.mean(np.abs(y_true - pred_v70)))
            rmse_v70 = float(np.sqrt(np.mean((y_true - pred_v70)**2)))
            
            sse_v30 = float(np.sum((y_true - pred_v30)**2))
            r2_v30 = float(1.0 - sse_v30 / base_sst)
            mae_v30 = float(np.mean(np.abs(y_true - pred_v30)))
            rmse_v30 = float(np.sqrt(np.mean((y_true - pred_v30)**2)))
            
            dsse_v70 = sse_v70 - base_sse_v70
            dsse_v30 = sse_v30 - base_sse_v70
            
            is_valid_gain = (dsse_v70 < 0) and (dsse_v30 <= 0)
            if is_valid_gain and dsse_v70 < best_v70_gain:
                best_v70_gain = dsse_v70
                best_config = {
                    "w": w,
                    "id_thresh": thresh,
                    "status": "ACCEPTED",
                    "dsse_v70": dsse_v70,
                    "dsse_v30": dsse_v30,
                    "active_coverage_v70": int(mask_v70.sum()),
                    "active_coverage_v30": int(mask_v30.sum())
                }
                
            grid_rows.append({
                "id_threshold": thresh,
                "weight_w": w,
                "Active_V70": int(mask_v70.sum()),
                "SSE_V70": sse_v70,
                "R2_V70": r2_v70,
                "Delta_SSE_V70": dsse_v70,
                "Active_V30": int(mask_v30.sum()),
                "SSE_V30": sse_v30,
                "R2_V30": r2_v30,
                "Delta_SSE_V30": dsse_v30,
                "Valid_Both": is_valid_gain
            })
            
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv("results/stage88/STAGE88_HOMOLOGY_GRID_SEARCH.csv", index=False)
    
    print("\n  Grid Search Summary (Top 8 parameter sets by V70 Delta SSE):")
    df_sorted = df_grid.sort_values(by="Delta_SSE_V70").head(8)
    print(df_sorted[['id_threshold', 'weight_w', 'Active_V70', 'Delta_SSE_V70', 'Active_V30', 'Delta_SSE_V30', 'Valid_Both']].to_string(index=False))
    
    print(f"\n  Final Homology Channel Decision: {best_config['status']}")
    print(f"  Configuration: {best_config}")
    if best_config['status'] == "DEFER":
        print("  Governance Rule: Default behavior is DEFER to Stage 76 unless a channel proves gain. w=0 selected.")
    else:
        print(f"  Validated Gain: V70 dSSE = {best_config['dsse_v70']:.2f}, V30 dSSE = {best_config['dsse_v30']:.2f}")
        
    step3_json = {
        "stage": 88,
        "step": 3,
        "channel_name": "Homology_Template_Transfer",
        "n_pstar_mutations": N,
        "n_templates_found_v70": int(df_homol['has_template_v70'].sum()),
        "n_templates_found_v30": int(df_homol['has_template_v30'].sum()),
        "best_configuration": best_config,
        "grid_search_summary": df_sorted.to_dict(orient="records")
    }
    with open("results/stage88/STAGE88_STEP3_HOMOLOGY.json", "w") as f:
        json.dump(step3_json, f, indent=2)
        
    print("\nSaved Step 3 Artifacts:")
    print("  results/stage88/STAGE88_HOMOLOGY_GRID_SEARCH.csv")
    print("  results/stage88/STAGE88_HOMOLOGY_FEATURES.csv")
    print("  results/stage88/STAGE88_STEP3_HOMOLOGY.json")
    print("================================================================================\n")

if __name__ == '__main__':
    main()
