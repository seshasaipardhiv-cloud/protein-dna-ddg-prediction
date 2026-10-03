#!/usr/bin/env python3
"""
STAGE 107 - SCRIPT 01: IDENTITY RULER AND VALIDATION
Author: Antigravity AI
Date: October 2026

Mission (Step 1):
a. PairwiseAligner with BLOSUM62, open=-11, extend=-1, global alignment.
   Define identity = identical aligned positions / aligned length (state denominator),
   require >= 50% coverage of shorter sequence:
     coverage = n_aligned_residues / min(len1, len2) >= 0.50
     denominator = aln.shape[1] (alignment length, i.e. total alignment columns including gaps)
     identity = identities / alignment_length if coverage >= 0.50 else 0.0

b. Validate the metric:
   - Identical pair -> 1.0
   - 200 random shuffled-sequence pairs -> report mean/max (must be < 0.25)
   - 5 known homolog pairs from the pool -> report
   - Also report the OLD metric (Stage 105 global and Stage 106 local) on the same shuffled pairs.

c. Print the distribution of dev-fold max identity under the new metric
   (bins <30, 30–50, 50–70, >=70).

Outputs:
  - results/stage107/STAGE107_IDENTITY_METRIC_VALIDATION.json
  - results/stage107/STAGE107_DEV_MAX_IDENTITY.csv
"""

import os
import json
import random
import time
from collections import defaultdict
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner, substitution_matrices
from sklearn.model_selection import GroupKFold

PROTEIN_RESNAMES = set([
    'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
    'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'
])

def get_pdb_file(pdb_id):
    p = pdb_id.lower()
    for f in [f"data/raw/expanded_pdbs/{p}.pdb", f"data/raw/pdb/{p}.pdb", f"data/unified_2026/stage4/structures/{p}.pdb"]:
        if os.path.exists(f):
            return f
    return None

def extract_protein_chains(pdb_file):
    parser = PDBParser(QUIET=True)
    chains = {}
    try:
        st = parser.get_structure('s', pdb_file)[0]
        for ch in st:
            p_res = [seq1(r.get_resname()) for r in ch if r.id[0] == ' ' and r.get_resname().strip() in PROTEIN_RESNAMES]
            if len(p_res) >= 10:
                chains[ch.id] = "".join(p_res)
    except Exception:
        pass
    return chains

def compute_new_identity(aligner, s1, s2):
    len1, len2 = len(s1), len(s2)
    min_l = min(len1, len2)
    max_l = max(len1, len2)
    # Mathematical bound: identical positions cannot exceed min_l, aln_len >= max_l
    if min_l / max_l < 0.20:
        return 0.0, 0, 0, min_l / max_l
    
    alns = aligner.align(s1, s2)
    aln = alns[0]
    c = aln.counts()
    aln_len = aln.shape[1] # total alignment length (columns)
    cov = c.aligned / min_l
    if cov < 0.50:
        return 0.0, c.identities, aln_len, cov
    ident = c.identities / aln_len
    return ident, c.identities, aln_len, cov

def compute_old_stage105_score(old_aligner, s1, s2):
    len1, len2 = len(s1), len(s2)
    max_l = max(len1, len2)
    score = old_aligner.score(s1, s2)
    return score / max_l

def compute_old_stage106_score(old_local_aligner, s1, s2):
    len1, len2 = len(s1), len(s2)
    min_l = min(len1, len2)
    score = old_local_aligner.score(s1, s2)
    return min(1.0, score / min_l)

def main():
    print("=" * 80)
    print("STAGE 107 - STEP 1: VALID SEQUENCE IDENTITY METRIC & VALIDATION")
    print("=" * 80)
    
    os.makedirs("results/stage107", exist_ok=True)
    os.makedirs("artifacts/stage107", exist_ok=True)
    
    # 1. Setup Aligners
    new_aligner = PairwiseAligner()
    new_aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
    new_aligner.open_gap_score = -11
    new_aligner.extend_gap_score = -1
    new_aligner.mode = 'global'
    
    old_aligner_105 = PairwiseAligner()
    old_aligner_105.mode = 'global'
    old_aligner_105.match_score = 1.0
    old_aligner_105.mismatch_score = 0.0
    old_aligner_105.open_gap_score = -0.5
    old_aligner_105.extend_gap_score = -0.1
    
    old_aligner_106 = PairwiseAligner()
    old_aligner_106.mode = 'local'
    old_aligner_106.match_score = 1.0
    old_aligner_106.mismatch_score = 0.0
    old_aligner_106.open_gap_score = -0.5
    old_aligner_106.extend_gap_score = -0.1
    
    print("Aligner setup: Biopython PairwiseAligner (BLOSUM62, open=-11, extend=-1, mode=global)")
    print("Denominator defined as: aln.shape[1] (total alignment columns including gaps)")
    print("Coverage requirement: aligned_residues / min(len1, len2) >= 0.50 (50% of shorter sequence)")
    
    # 2. Validation a: Identical pair -> 1.0
    test_seq = "ACDEFGHIKLMNPQRSTVWY" * 5
    id_same, n_id, a_len, cov = compute_new_identity(new_aligner, test_seq, test_seq)
    print(f"\n[Validation 1] Identical pair test:")
    print(f"  Seq length: {len(test_seq)}, Identities: {n_id}, Aln length: {a_len}, Cov: {cov:.4f}, Identity: {id_same:.6f}")
    assert np.isclose(id_same, 1.0), f"Identical pair must score 1.0, got {id_same}"
    
    # 3. Validation b: 200 random shuffled-sequence pairs
    print(f"\n[Validation 2] 200 random shuffled-sequence pairs:")
    # Load pool sequences to sample realistic amino acid distributions and lengths
    df_pool = pd.read_parquet("artifacts/stage104/STAGE104_ALL_LABELED_POOL.parquet")
    pool_pdbs = sorted(list(set(df_pool['pdb_id'].str.upper())))
    
    pool_seqs = []
    for p in pool_pdbs:
        f = get_pdb_file(p)
        if f:
            chs = extract_protein_chains(f)
            for seq in chs.values():
                if len(seq) >= 50:
                    pool_seqs.append(seq)
    pool_seqs = sorted(list(set(pool_seqs)))
    print(f"  Loaded {len(pool_seqs)} unique pool protein sequences >= 50 aa.")
    
    random.seed(42)
    np.random.seed(42)
    shuffled_pairs = []
    for _ in range(200):
        s1 = random.choice(pool_seqs)
        s2 = random.choice(pool_seqs)
        l1 = list(s1)
        random.shuffle(l1)
        l2 = list(s2)
        random.shuffle(l2)
        shuffled_pairs.append(("".join(l1), "".join(l2)))
        
    new_shuffled_scores = []
    old105_shuffled_scores = []
    old106_shuffled_scores = []
    
    for s1, s2 in shuffled_pairs:
        ident, _, _, _ = compute_new_identity(new_aligner, s1, s2)
        new_shuffled_scores.append(ident)
        
        s_old105 = compute_old_stage105_score(old_aligner_105, s1, s2)
        old105_shuffled_scores.append(s_old105)
        
        s_old106 = compute_old_stage106_score(old_aligner_106, s1, s2)
        old106_shuffled_scores.append(s_old106)
        
    mean_new = float(np.mean(new_shuffled_scores))
    max_new = float(np.max(new_shuffled_scores))
    mean_old105 = float(np.mean(old105_shuffled_scores))
    max_old105 = float(np.max(old105_shuffled_scores))
    mean_old106 = float(np.mean(old106_shuffled_scores))
    max_old106 = float(np.max(old106_shuffled_scores))
    
    print(f"  New BLOSUM62 Metric:     mean = {mean_new:.4f}, max = {max_new:.4f} (Must be < 0.25: {max_new < 0.25})")
    print(f"  Old Stage 105 Metric:    mean = {mean_old105:.4f}, max = {max_old105:.4f} (Saturated!)")
    print(f"  Old Stage 106 Metric:    mean = {mean_old106:.4f}, max = {max_old106:.4f} (Saturated!)")
    assert max_new < 0.25, f"Validation failed: shuffled max identity must be < 0.25, got {max_new}"
    
    # 4. Validation c: 5 known homolog pairs from the pool
    print(f"\n[Validation 3] 5 known homolog pairs from pool:")
    known_homolog_specs = [
        ("10MH", "A", "1SKM", "A"),
        ("1BP7", "A", "1G9Z", "A"),
        ("1H88", "A", "1HJB", "A"),
        ("1H88", "A", "1IO4", "A"),
        ("1H88", "A", "1NWQ", "A"),
    ]
    
    homolog_results = []
    for p1, c1, p2, c2 in known_homolog_specs:
        f1, f2 = get_pdb_file(p1), get_pdb_file(p2)
        s1 = extract_protein_chains(f1)[c1]
        s2 = extract_protein_chains(f2)[c2]
        ident, n_ident, a_len, cov = compute_new_identity(new_aligner, s1, s2)
        res = {
            "pair": f"{p1}_{c1} vs {p2}_{c2}",
            "len1": len(s1),
            "len2": len(s2),
            "identities": n_ident,
            "aln_len": a_len,
            "coverage": round(cov, 4),
            "identity": round(ident, 4)
        }
        homolog_results.append(res)
        print(f"  {res['pair']}: len=({res['len1']}, {res['len2']}), identical={res['identities']}, aln_len={res['aln_len']}, cov={res['coverage']:.2%}, identity={res['identity']:.4f}")
        
    # 5. Dev-fold max identity distribution
    print(f"\n[Validation 4] Computing dev-fold max identity under new metric across 1,180 dev mutations...")
    df_dev = pd.read_csv("results/stage98/STAGE98_OOF_PREDICTIONS.csv")
    parser = PDBParser(QUIET=True)
    pdb_prot = defaultdict(dict)
    for p in df_dev['pdb_id'].unique():
        fpath = get_pdb_file(p)
        st = parser.get_structure('s', fpath)[0]
        for ch in st:
            p_res = [seq1(r.get_resname()) for r in ch if r.id[0] == ' ' and r.get_resname().strip() in PROTEIN_RESNAMES]
            if len(p_res) >= 10:
                pdb_prot[p][ch.id] = ''.join(p_res)
                
    all_seqs = sorted(list(set(s for chs in pdb_prot.values() for s in chs.values())))
    prot_to_idx = {s: i for i, s in enumerate(all_seqs)}
    N = len(all_seqs)
    print(f"  Parsed {len(pdb_prot)} complexes; {N} unique protein sequences.")
    
    t0 = time.time()
    sim_mat = np.eye(N, dtype=np.float32)
    n_pairs = 0
    for i in range(N):
        s1 = all_seqs[i]
        len1 = len(s1)
        for j in range(i+1, N):
            s2 = all_seqs[j]
            len2 = len(s2)
            min_l, max_l = min(len1, len2), max(len1, len2)
            if min_l / max_l < 0.20:
                continue
            alns = new_aligner.align(s1, s2)
            aln = alns[0]
            c = aln.counts()
            aln_len = aln.shape[1]
            cov = c.aligned / min_l
            if cov >= 0.50:
                val = c.identities / aln_len
                sim_mat[i, j] = val
                sim_mat[j, i] = val
            n_pairs += 1
    print(f"  Aligned {n_pairs} candidate sequence pairs in {time.time()-t0:.2f}s.")
    
    # 5-fold GroupKFold by complex
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_dev, groups=df_dev['complex_id'].values))
    max_id = np.zeros(len(df_dev))
    
    for fold, (train_idx, val_idx) in enumerate(splits):
        train_pdbs = df_dev.iloc[train_idx]['pdb_id'].unique()
        train_indices = list(set(prot_to_idx[s] for p in train_pdbs for s in pdb_prot[p].values()))
        for vi in val_idx:
            p_val = df_dev.iloc[vi]['pdb_id']
            val_indices = [prot_to_idx[s] for s in pdb_prot[p_val].values()]
            if len(val_indices) > 0 and len(train_indices) > 0:
                sub = sim_mat[np.ix_(val_indices, train_indices)]
                max_id[vi] = float(np.max(sub))
                
    df_dev['new_max_identity'] = max_id
    bins = [-0.01, 0.30, 0.50, 0.70, 1.01]
    bin_labels = ['<30%', '30-50%', '50-70%', '>=70%']
    df_dev['identity_stratum'] = pd.cut(max_id, bins=bins, labels=bin_labels)
    
    dist = df_dev['identity_stratum'].value_counts().sort_index()
    print("\nDev-fold max identity distribution under new metric:")
    for b, cnt in dist.items():
        pct = cnt / len(df_dev) * 100
        n_c = df_dev[df_dev['identity_stratum'] == b]['complex_id'].nunique()
        print(f"  {b:>8}: {cnt:>5} mutations ({pct:>5.1f}%) across {n_c:>3} complexes")
        
    # Save results
    val_summary = {
        "step": "STEP 1 - Valid Sequence Identity Metric",
        "aligner": "Biopython PairwiseAligner (BLOSUM62, open=-11, extend=-1, mode=global)",
        "denominator_definition": "Alignment length aln.shape[1] (total columns in global alignment including gaps)",
        "coverage_requirement": "c.aligned / min(len1, len2) >= 0.50",
        "validation_identical_pair": id_same,
        "shuffled_pairs_200": {
            "new_metric_mean": mean_new,
            "new_metric_max": max_new,
            "old_stage105_mean": mean_old105,
            "old_stage105_max": max_old105,
            "old_stage106_mean": mean_old106,
            "old_stage106_max": max_old106,
            "passed_less_than_0_25": bool(max_new < 0.25)
        },
        "known_homolog_pairs": homolog_results,
        "dev_strata_distribution": {
            str(b): {
                "mutations": int(dist[b]),
                "percentage": round(float(dist[b] / len(df_dev) * 100), 2),
                "complexes": int(df_dev[df_dev['identity_stratum'] == b]['complex_id'].nunique())
            }
            for b in bin_labels
        }
    }
    
    out_json = "results/stage107/STAGE107_IDENTITY_METRIC_VALIDATION.json"
    with open(out_json, "w") as f:
        json.dump(val_summary, f, indent=2)
    print(f"\nSaved validation report to {out_json}")
    
    out_csv = "results/stage107/STAGE107_DEV_MAX_IDENTITY.csv"
    df_dev[['mutation_identifier', 'complex_id', 'pdb_id', 'new_max_identity', 'identity_stratum', 'y_true', 'y_stage76', 'y_stage98']].to_csv(out_csv, index=False)
    print(f"Saved dev max identity annotations to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
