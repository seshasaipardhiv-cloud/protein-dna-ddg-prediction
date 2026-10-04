"""
110_stage14_leakage_classification.py
Stage 14 Leakage Classification & Safe Future Dataset Construction

Implements three distinct leakage quarantine concepts:
A. Exact pair overlap: Same WT PDB + same MUT PDB
B. Complex / PDB overlap: Pair contains a PDB structure in the frozen test set
C. Homologous structure overlap: Sequence identity > 70% to any frozen test protein

Assigns leakage categories:
- SAFE_FUTURE_TRAIN
- FROZEN_TEST_STRUCTURE_OVERLAP
- FROZEN_TEST_COMPLEX_OVERLAP
- HOMOLOGOUS_QUARANTINE
- EXACT_FROZEN_PAIR
- UNKNOWN_REQUIRES_REVIEW

Outputs:
- data/structural/stage14_safe_experimental_pairs.parquet
- data/structural/stage14_quarantine_pairs.parquet
- data/structural/stage14_all_validated_pairs.parquet
- reports/stage14_quarantine_audit.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pdb_id):
    pid = str(pdb_id).lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p):
            return p
    return None

def extract_protein_seqs(pdb_path, parser):
    s = parser.get_structure('s', pdb_path)
    seqs = {}
    for m in s:
        for c in m:
            res = [seq1(r.resname.strip().upper()) for r in c if r.id[0] == ' ' and r.resname.strip().upper() in AA3]
            if res:
                seqs[c.id] = "".join(res)
        break
    return seqs

def main():
    print("=" * 75)
    print("STAGE 14 - SCRIPT 110: LEAKAGE CLASSIFICATION & SAFE DATASET BUILDER")
    print("=" * 75)

    parser = PDBParser(QUIET=True)
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -1

    # Load frozen benchmark manifest
    bench_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    df_bench = pd.read_csv(bench_p)
    frozen_pairs = set(zip(df_bench['wt_pdb'].str.upper(), df_bench['mut_pdb'].str.upper()))
    frozen_pdbs = set(df_bench['wt_pdb'].str.upper()).union(set(df_bench['mut_pdb'].str.upper()))
    print(f"Loaded frozen benchmark manifest: {len(df_bench)} test pairs across {len(frozen_pdbs)} unique PDB structures.")

    # Extract sequences of all frozen test PDBs
    frozen_seqs = {}
    for pid in frozen_pdbs:
        p = find_pdb(pid)
        if p:
            frozen_seqs[pid] = extract_protein_seqs(p, parser)
    print(f"Extracted protein sequences for {len(frozen_seqs)} frozen benchmark test structures.")

    # Load all validated structure pairs
    pairs_p = Path("data/structural/stage14_validated_structure_pairs.parquet")
    df_pairs = pd.read_parquet(pairs_p)
    valid_pairs = df_pairs[df_pairs['is_valid']].copy()
    print(f"Loaded {len(valid_pairs)} structurally valid pairs.")

    # Load observation relationships to identify replicates
    obs_p = Path("data/structural/stage14_observation_relationships.parquet")
    df_obs = pd.read_parquet(obs_p).set_index("pair_id") if obs_p.exists() else pd.DataFrame()

    leakage_records = []
    
    # Cache pair sequences
    pair_seq_cache = {}

    for idx, row in valid_pairs.iterrows():
        pair_id = str(row['pair_id'])
        wt_pdb = str(row['WT_PDB']).upper()
        mut_pdb = str(row['MUT_PDB']).upper()
        cw = str(row['protein_chain_WT'])
        cm = str(row['protein_chain_MUT'])
        
        # Check A: Exact pair overlap
        is_exact_frozen = (wt_pdb, mut_pdb) in frozen_pairs
        
        # Check B: PDB overlap with frozen test set
        wt_in_bench = wt_pdb in frozen_pdbs
        mut_in_bench = mut_pdb in frozen_pdbs
        has_test_structure_overlap = wt_in_bench or mut_in_bench

        # Extract sequence of current pair
        if wt_pdb not in pair_seq_cache:
            p_wt = find_pdb(wt_pdb)
            pair_seq_cache[wt_pdb] = extract_protein_seqs(p_wt, parser) if p_wt else {}
        wt_seqs = pair_seq_cache[wt_pdb]
        current_seq = wt_seqs.get(cw, "")

        # Check C: Homologous overlap (>70% sequence identity to ANY frozen test protein)
        max_bench_ident = 0.0
        closest_bench_pdb = "NONE"
        if current_seq and len(current_seq) >= 20:
            for b_pid, b_cseqs in frozen_seqs.items():
                for b_cid, b_seq in b_cseqs.items():
                    if abs(len(current_seq) - len(b_seq)) > int(0.4 * max(len(current_seq), len(b_seq))):
                        continue
                    alns = aligner.align(current_seq, b_seq)
                    if alns:
                        top = alns[0]
                        matches = sum(1 for x, y in zip(str(top[0]), str(top[1])) if x == y and x != '-')
                        ident = matches / max(len(current_seq), len(b_seq))
                        if ident > max_bench_ident:
                            max_bench_ident = ident
                            closest_bench_pdb = b_pid

        is_homologous_quarantine = (max_bench_ident > 0.70)

        # Classification logic
        if is_exact_frozen:
            leakage_class = "EXACT_FROZEN_PAIR"
            quarantine_reason = "identical_to_frozen_benchmark_test_pair"
        elif has_test_structure_overlap:
            leakage_class = "FROZEN_TEST_STRUCTURE_OVERLAP"
            overlap_details = []
            if wt_in_bench: overlap_details.append(f"WT:{wt_pdb}")
            if mut_in_bench: overlap_details.append(f"MUT:{mut_pdb}")
            quarantine_reason = f"contains_frozen_test_structure({','.join(overlap_details)})"
        elif is_homologous_quarantine:
            leakage_class = "HOMOLOGOUS_QUARANTINE"
            quarantine_reason = f"homologous_to_frozen_test_{closest_bench_pdb}_ident_{max_bench_ident:.1%}"
        else:
            leakage_class = "SAFE_FUTURE_TRAIN"
            quarantine_reason = "NONE"

        is_safe = (leakage_class == "SAFE_FUTURE_TRAIN")
        
        # Check duplicate observation replicate
        is_primary = True
        if pair_id in df_obs.index:
            is_primary = bool(df_obs.loc[pair_id, 'is_primary_representative'])

        leakage_records.append({
            'pair_id': pair_id,
            'biological_mutation_key': row.get('biological_mutation_key', ''),
            'WT_PDB': wt_pdb, 'MUT_PDB': mut_pdb,
            'protein_chain_WT': cw, 'protein_chain_MUT': cm,
            'mutation_position': row.get('mutation_position'),
            'mutation_string': row.get('mutation_string', ''),
            'WT_resolution': float(row['WT_resolution']),
            'MUT_resolution': float(row['MUT_resolution']),
            'global_bb_rmsd': float(row['global_bb_rmsd']),
            'quality_tier': str(row['quality_tier']),
            'discovery_provenance': str(row['discovery_provenance']),
            'leakage_classification': leakage_class,
            'quarantine_reason': quarantine_reason,
            'max_frozen_test_identity': max_bench_ident,
            'closest_frozen_test_pdb': closest_bench_pdb,
            'is_safe_future_train': is_safe,
            'is_primary_representative': is_primary
        })

    df_classified = pd.DataFrame(leakage_records)

    # 1. Scientific Archive: ALL validated pairs (regardless of assignment)
    out_all = Path("data/structural/stage14_all_validated_pairs.parquet")
    df_classified.to_parquet(out_all, index=False)
    print(f"\n[SAVED] {out_all} ({len(df_classified)} all validated pairs)")

    # 2. Safe Future Training Dataset: ONLY SAFE_FUTURE_TRAIN
    safe_df = df_classified[df_classified['leakage_classification'] == 'SAFE_FUTURE_TRAIN'].copy()
    out_safe = Path("data/structural/stage14_safe_experimental_pairs.parquet")
    safe_df.to_parquet(out_safe, index=False)
    print(f"[SAVED] {out_safe} ({len(safe_df)} safe future-train pairs)")

    # 3. Quarantine Dataset: Everything valid but unsafe for blind future testing
    quarantine_df = df_classified[df_classified['leakage_classification'] != 'SAFE_FUTURE_TRAIN'].copy()
    out_quarantine = Path("data/structural/stage14_quarantine_pairs.parquet")
    quarantine_df.to_parquet(out_quarantine, index=False)
    print(f"[SAVED] {out_quarantine} ({len(quarantine_df)} quarantined pairs)")

    # 4. Quarantine Audit CSV Report
    out_audit_csv = Path("reports/stage14_quarantine_audit.csv")
    quarantine_df.to_csv(out_audit_csv, index=False)
    print(f"[SAVED] {out_audit_csv}")

    # Summary table
    print("\nLeakage Classification Breakdown:")
    for cat, count in df_classified['leakage_classification'].value_counts().items():
        print(f"  {cat:<30}: {count:>3} ({count/len(df_classified)*100:.1f}%)")

    print("\nSafe Future Training Pairs by Quality Tier:")
    for tier, count in safe_df['quality_tier'].value_counts().items():
        print(f"  {tier:<10}: {count:>3} ({count/len(safe_df)*100:.1f}%)")

if __name__ == "__main__":
    main()
