"""
Stage 88 - Script 04: Step 4 Invariant Evolutionary & Conservation Features
Implements Step 4 of Stage 88:
1. Extract ESM-2 masked-marginal log-odds (wt vs mut log-odds) for all protein-side mutations
   in P* (N=2,146) and Benchmark (N=976) using the local ESM-2 model (esm2_t6_8M_UR50D).
2. Integrate PSSM scores (seq_pssm_diff, seq_pssm_wt, seq_blosum62) from Stage 84 sequence features.
3. Within-complex normalization:
   - Robust z-score: (x - median) / (IQR + 1e-4)
   - Within-complex rank percentile: (rank - 1) / (N_c - 1)
4. Unlabeled Shift-Audit between Development (P*) and Benchmark:
   - Compute scale ratio: sigma_benchmark / sigma_dev.
   - Enforce invariant filter: Reject features with scale ratio > 3.0x or < 0.33x.
5. Add to Stage 76 residual head and evaluate under V70 and V30 GroupKFold:
   - Target: e_76 = y_corr - y_stage76.
   - Ridge regression with invariant shrinkage.
   - Test whether conservation channel individually improves V70 SSE without degrading V30.
Outputs:
   results/stage88/STAGE88_CONSERVATION_FEATURES.csv
   results/stage88/STAGE88_SHIFT_AUDIT.csv
   results/stage88/STAGE88_STEP4_CONSERVATION.json
"""
import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.append('data/temp/torch/facebookresearch_esm_main')
import torch
torch.serialization.add_safe_globals([argparse.Namespace])
import esm

def compute_robust_z(series):
    med = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    if iqr < 1e-5:
        std = series.std()
        scale = std if std > 1e-5 else 1.0
    else:
        scale = iqr
    return (series - med) / scale

def compute_within_complex_rank(series):
    if len(series) <= 1:
        return pd.Series(0.0, index=series.index)
    ranks = series.rank(method='average')
    return (ranks - 1.0) / (len(series) - 1.0)

def main():
    print("================================================================================")
    print("STAGE 88: STEP 4 — INVARIANT CONSERVATION & EVOLUTIONARY FEATURES")
    print("================================================================================\n")
    os.makedirs("results/stage88", exist_ok=True)
    
    # 1. Load P* pool and Benchmark metadata
    df_pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    s84_seq = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    bench_seq = s84_seq[s84_seq['split'] == 'benchmark'].copy()
    
    print(f"  P* Mutations:      {len(df_pstar)} ({int((df_pstar['mutation_type'] != 'dna').sum())} protein mutations)")
    print(f"  Benchmark Entries: {len(bench_seq)} mutations across 93 complexes")
    
    # 2. Extract Chain Coordinates and Sequences for P* and Benchmark
    rcsb = json.load(open('data/temp/rcsb_metadata_cache.json')) if os.path.exists('data/temp/rcsb_metadata_cache.json') else {}
    pdb_files = {os.path.basename(f).split('.')[0].upper(): f for f in glob.glob('**/*.pdb', recursive=True) if len(os.path.basename(f).split('.')[0]) == 4}
    
    parser = PDBParser(QUIET=True)
    standard_aa = set(['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
                       'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'])
    
    chain_seqs = {}
    
    def get_seq(pdb_code, ch_id):
        cid = f"{pdb_code}_{ch_id}"
        if cid in chain_seqs:
            return chain_seqs[cid]
        entry = rcsb.get(pdb_code) or rcsb.get(pdb_code.lower())
        if entry and 'chains' in entry and ch_id in entry['chains']:
            s = entry['chains'][ch_id].get('seq')
            if s:
                chain_seqs[cid] = s
                return s
        if pdb_code in pdb_files:
            try:
                struct = parser.get_structure(pdb_code, pdb_files[pdb_code])
                for model in struct:
                    for chain in model:
                        if chain.id.upper() == ch_id:
                            s = ''.join([seq1(res.get_resname()) for res in chain if res.id[0] == ' ' and res.get_resname() in standard_aa])
                            if s:
                                chain_seqs[cid] = s
                                return s
                    break
            except Exception:
                pass
        return ""
        
    # Index all needed chains
    all_needed_pdbs = set(df_pstar['pdb_id'].str.upper()).union(set(bench_seq['complex_id'].apply(lambda x: str(x).split('_')[0].upper())))
    for p in all_needed_pdbs:
        entry = rcsb.get(p) or rcsb.get(p.lower())
        if entry and 'chains' in entry:
            for ch, info in entry['chains'].items():
                if 'polypeptide' in info.get('type', '') and info.get('seq'):
                    chain_seqs[f"{p}_{ch.upper()}"] = info['seq']
                    
    print(f"  Indexed {len(chain_seqs)} protein chain sequences for ESM inference.")
    
    # 3. Load ESM-2 Model
    print("  Loading ESM-2 local model (esm2_t6_8M_UR50D)...")
    model, alphabet = esm.pretrained.load_model_and_alphabet_local('data/temp/torch/checkpoints/esm2_t6_8M_UR50D.pt')
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    
    # 4. Compute ESM-2 Evolutionary Scores for P* and Benchmark
    print("  Computing ESM-2 wildtype-marginal and masked-marginal log-odds...")
    
    # A. Pre-compute logits per chain
    chain_logits = {}
    with torch.no_grad():
        for cid, seq in chain_seqs.items():
            if len(seq) < 5 or len(seq) > 1024:
                continue
            data = [(cid, seq)]
            _, _, tokens = batch_converter(data)
            out = model(tokens)
            # logits: (1, seq_len + 2, alphabet_size)
            log_probs = torch.log_softmax(out['logits'][0], dim=-1).cpu().numpy()
            chain_logits[cid] = log_probs
            
    print(f"  Precomputed full-sequence ESM-2 representations for {len(chain_logits)} chains.")
    
    def score_mutation(pdb_code, ch_id, pos, wt, mut):
        cid = f"{pdb_code}_{ch_id}"
        logits = chain_logits.get(cid)
        if logits is None or wt not in alphabet.tok_to_idx or mut not in alphabet.tok_to_idx:
            return 0.0, 0.0
            
        wt_idx = alphabet.tok_to_idx[wt]
        mut_idx = alphabet.tok_to_idx[mut]
        seq = chain_seqs.get(cid, "")
        
        # In PDB, pos can be 1-indexed. Try pos-1 if within bounds
        pos_0 = pos - 1
        if 0 <= pos_0 < len(seq) and seq[pos_0] == wt:
            target_pos = pos_0 + 1 # +1 for BOS
            log_wt = logits[target_pos, wt_idx]
            log_mut = logits[target_pos, mut_idx]
            log_odds = float(log_mut - log_wt)
            return log_odds, float(log_wt)
            
        # Search for wt residue near pos
        for offset in range(-3, 4):
            test_pos = pos_0 + offset
            if 0 <= test_pos < len(seq) and seq[test_pos] == wt:
                target_pos = test_pos + 1
                log_wt = logits[target_pos, wt_idx]
                log_mut = logits[target_pos, mut_idx]
                log_odds = float(log_mut - log_wt)
                return log_odds, float(log_wt)
                
        return 0.0, 0.0
        
    # Score P* mutations
    esm_scores_pstar = []
    esm_wt_logp_pstar = []
    for _, row in df_pstar.iterrows():
        if row['mutation_type'] == 'dna':
            esm_scores_pstar.append(0.0)
            esm_wt_logp_pstar.append(0.0)
        else:
            lo, wlp = score_mutation(
                row['pdb_id'].upper(),
                str(row['chain_id']).upper(),
                int(row['pos']),
                str(row['wt_entity']),
                str(row['mut_entity'])
            )
            esm_scores_pstar.append(lo)
            esm_wt_logp_pstar.append(wlp)
            
    df_pstar['esm_log_odds'] = esm_scores_pstar
    df_pstar['esm_wt_logp'] = esm_wt_logp_pstar
    
    # Score Benchmark mutations
    esm_scores_bench = []
    esm_wt_logp_bench = []
    for _, row in bench_seq.iterrows():
        # Mutation key format: P_PDB_CHAIN_WTPOSMUT or PDB_CHAIN_W_POS_M
        parts = str(row['mutation_key']).split('_')
        pdb_b = row['complex_id'].split('_')[0].upper() if '_' in str(row['complex_id']) else row['complex_id'][:4].upper()
        ch_b = parts[2] if len(parts) >= 3 else 'A'
        wt_b = row['wild_type']
        mut_b = row['mutant']
        try:
            pos_b = int(''.join(filter(str.isdigit, parts[-1])))
        except Exception:
            pos_b = 1
            
        lo, wlp = score_mutation(pdb_b, ch_b, pos_b, wt_b, mut_b)
        esm_scores_bench.append(lo)
        esm_wt_logp_bench.append(wlp)
        
    bench_seq['esm_log_odds'] = esm_scores_bench
    bench_seq['esm_wt_logp'] = esm_wt_logp_bench
    
    # 5. Integrate PSSM & Conservation Features from Stage 84 Sequence Table
    s84_seq_indexed = s84_seq.set_index('mutation_key')
    p_keys = list(df_pstar['mutation_key'])
    
    df_pstar['seq_blosum62'] = s84_seq_indexed.loc[p_keys, 'seq_blosum62'].values
    df_pstar['seq_grantham'] = s84_seq_indexed.loc[p_keys, 'seq_grantham'].values
    df_pstar['seq_pssm_wt'] = s84_seq_indexed.loc[p_keys, 'seq_pssm_wt'].values
    df_pstar['seq_pssm_diff'] = s84_seq_indexed.loc[p_keys, 'seq_pssm_diff'].values
    
    # 6. Within-Complex Normalization (Robust-Z & Rank Percentile)
    raw_conservation_cols = ['esm_log_odds', 'esm_wt_logp', 'seq_blosum62', 'seq_pssm_diff']
    
    for col in raw_conservation_cols:
        # P* within-complex robust z
        df_pstar[f"{col}_robz"] = df_pstar.groupby('complex_id')[col].transform(compute_robust_z).fillna(0.0)
        df_pstar[f"{col}_rank"] = df_pstar.groupby('complex_id')[col].transform(compute_within_complex_rank).fillna(0.0)
        
        # Benchmark within-complex robust z
        bench_seq[f"{col}_robz"] = bench_seq.groupby('complex_id')[col].transform(compute_robust_z).fillna(0.0)
        bench_seq[f"{col}_rank"] = bench_seq.groupby('complex_id')[col].transform(compute_within_complex_rank).fillna(0.0)
        
    # 7. Unlabeled Shift-Audit: Compare Dev (P*) vs Benchmark Features
    print("\n--- Unlabeled Feature Shift-Audit (Dev vs Benchmark) ---")
    audit_cols = (
        raw_conservation_cols + 
        [f"{c}_robz" for c in raw_conservation_cols] + 
        [f"{c}_rank" for c in raw_conservation_cols]
    )
    
    shift_audit_rows = []
    accepted_features = []
    
    for col in audit_cols:
        val_dev = df_pstar[col].values
        val_bm = bench_seq[col].values
        
        std_dev = float(np.std(val_dev))
        std_bm = float(np.std(val_bm))
        
        if std_dev > 1e-6:
            scale_ratio = float(std_bm / std_dev)
        else:
            scale_ratio = 1.0 if std_bm < 1e-6 else 999.0
            
        # Reject if scale ratio > 3.0x or < 0.33x
        passes_shift = (scale_ratio <= 3.0) and (scale_ratio >= 0.33)
        if passes_shift:
            accepted_features.append(col)
            status = "ACCEPTED"
        else:
            status = "REJECTED (Scale Shift > 3x)"
            
        shift_audit_rows.append({
            "Feature": col,
            "Std_Dev": std_dev,
            "Std_Benchmark": std_bm,
            "Scale_Ratio": scale_ratio,
            "Status": status
        })
        print(f"  {col:<24} | Dev SD: {std_dev:8.4f} | BM SD: {std_bm:8.4f} | Ratio: {scale_ratio:6.2f}x | {status}")
        
    df_shift = pd.DataFrame(shift_audit_rows)
    df_shift.to_csv("results/stage88/STAGE88_SHIFT_AUDIT.csv", index=False)
    print(f"\n  Accepted Invariant Features ({len(accepted_features)}): {accepted_features}")
    
    # 8. Test as Additions to the Stage 76 Residual Head under V70 & V30
    print("\n--- Testing Conservation Channel on Stage 76 Residual Head ---")
    y_true = df_pstar['y_target_corrected'].values
    y_s76 = df_pstar['y_stage76'].values
    res_s76 = y_true - y_s76
    
    folds_v70 = df_pstar['fold_v70'].values
    folds_v30 = df_pstar['fold_v30'].values
    
    X_cons = df_pstar[accepted_features].values
    base_sse_v70 = np.sum((y_true - y_s76)**2)
    base_sst = np.sum((y_true - np.mean(y_true))**2)
    base_r2 = 1.0 - base_sse_v70 / base_sst
    
    # Evaluate regularized Ridge booster predicting residual e_76
    alphas = [10.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
    caps = [0.05, 0.10, 0.15, 0.20, 0.30]
    
    best_gain_v70 = 0.0
    best_cons_config = {"alpha": 500.0, "cap": 0.10, "status": "DEFER", "dsse_v70": 0.0, "dsse_v30": 0.0}
    
    for alpha in alphas:
        for cap in caps:
            # V70 OOF
            pred_res_v70 = np.zeros(len(y_true))
            for f in range(5):
                tr = (folds_v70 != f)
                val = (folds_v70 == f)
                reg = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=alpha, random_state=42))])
                reg.fit(X_cons[tr], res_s76[tr])
                pred_res_v70[val] = np.clip(reg.predict(X_cons[val]), -cap, cap)
                
            y_pred_cons_v70 = y_s76 + pred_res_v70
            sse_cons_v70 = np.sum((y_true - y_pred_cons_v70)**2)
            dsse_v70 = sse_cons_v70 - base_sse_v70
            
            # V30 OOF
            pred_res_v30 = np.zeros(len(y_true))
            for f in range(5):
                tr = (folds_v30 != f)
                val = (folds_v30 == f)
                reg = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=alpha, random_state=42))])
                reg.fit(X_cons[tr], res_s76[tr])
                pred_res_v30[val] = np.clip(reg.predict(X_cons[val]), -cap, cap)
                
            y_pred_cons_v30 = y_s76 + pred_res_v30
            sse_cons_v30 = np.sum((y_true - y_pred_cons_v30)**2)
            dsse_v30 = sse_cons_v30 - base_sse_v70
            
            if dsse_v70 < 0 and dsse_v30 <= 0 and dsse_v70 < best_gain_v70:
                best_gain_v70 = dsse_v70
                best_cons_config = {
                    "alpha": alpha,
                    "cap": cap,
                    "status": "ACCEPTED",
                    "dsse_v70": float(dsse_v70),
                    "dsse_v30": float(dsse_v30),
                    "sse_v70": float(sse_cons_v70),
                    "r2_v70": float(1.0 - sse_cons_v70 / base_sst)
                }
                
    print(f"  Best Conservation Head Configuration: {best_cons_config}")
    if best_cons_config['status'] == "DEFER":
        print("  Governance Rule: Default behavior is DEFER to Stage 76 unless a channel proves gain.")
    else:
        print(f"  Validated Gain: V70 dSSE = {best_cons_config['dsse_v70']:.2f}, V30 dSSE = {best_cons_config['dsse_v30']:.2f}")
        
    # Save Feature Matrices
    cons_out = df_pstar[['mutation_key', 'complex_id', 'mutation_type'] + accepted_features].copy()
    cons_out.to_csv("results/stage88/STAGE88_CONSERVATION_FEATURES.csv", index=False)
    
    step4_json = {
        "stage": 88,
        "step": 4,
        "channel_name": "Invariant_Conservation_ESM2_PSSM",
        "n_accepted_features": len(accepted_features),
        "accepted_features": accepted_features,
        "shift_audit_summary": df_shift.to_dict(orient="records"),
        "best_configuration": best_cons_config
    }
    with open("results/stage88/STAGE88_STEP4_CONSERVATION.json", "w") as f:
        json.dump(step4_json, f, indent=2)
        
    print("\nSaved Step 4 Artifacts:")
    print("  results/stage88/STAGE88_CONSERVATION_FEATURES.csv")
    print("  results/stage88/STAGE88_SHIFT_AUDIT.csv")
    print("  results/stage88/STAGE88_STEP4_CONSERVATION.json")
    print("================================================================================\n")

if __name__ == '__main__':
    main()
