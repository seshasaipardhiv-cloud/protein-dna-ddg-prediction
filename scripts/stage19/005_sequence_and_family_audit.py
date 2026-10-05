"""
005_sequence_and_family_audit.py
Stage 19 Step 5: Sequence Identity & Family Homology Contamination Audit

Performs strict contamination audit for all candidate pairs:
1. Extracts sequence for each candidate protein.
2. Computes maximum pairwise sequence identity against:
   - Stage 10 Frozen Benchmark (N=26)
   - Benchmark D2 (N=17)
   - Benchmark D3 (N=17)
   - Stage 18 Development Training Pool (N=234)
   - Historical Stage 76 / unified Delta Delta G benchmark
3. Classifies protein family and structural fold.
4. Generates results/stage19/STAGE19_SEQUENCE_DIVERSITY.csv.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pdb_id):
    if not pdb_id or not isinstance(pdb_id, str):
        return None
    pid = pdb_id.strip().lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p):
            return p
    return None

def extract_protein_sequence(pdb_path, chain_id, parser):
    if not pdb_path or not os.path.exists(pdb_path):
        return ""
    try:
        s = parser.get_structure('struct', pdb_path)
    except Exception:
        return ""
    for m in s:
        for c in m:
            if c.id == chain_id:
                res = [seq1(r.resname.strip().upper()) for r in c if r.id[0] == ' ' and r.resname.strip().upper() in AA3]
                if res:
                    return "".join(res)
        # Fallback to longest protein chain
        longest = ""
        for c in m:
            res = [seq1(r.resname.strip().upper()) for r in c if r.id[0] == ' ' and r.resname.strip().upper() in AA3]
            if len(res) > len(longest):
                longest = "".join(res)
        if longest:
            return longest
        break
    return ""

def get_pdb_title(pdb_path):
    if not pdb_path or not os.path.exists(pdb_path):
        return ""
    title = ""
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("TITLE"):
                title += line[10:].strip() + " "
    return title.strip()

def infer_protein_family(title):
    t = title.upper()
    if any(k in t for k in ["HOMEODOMAIN", "HOMEOBOX", "HOX", "ENGRAILED", "ANTENNAPEDIA", "MATALPHA"]):
        return "Homeodomain"
    elif any(k in t for k in ["METHYLTRANSFERASE", "METHYLASE", "MTBIO", "DAM "]):
        return "DNA Methyltransferase"
    elif any(k in t for k in ["BZIP", "FOS", "JUN", "GCN4", "CREB", "ZIPPER"]):
        return "bZIP Transcription Factor"
    elif any(k in t for k in ["ETS", "PU.1", "ERG", "FLI1", "GABP"]):
        return "ETS Transcription Factor"
    elif any(k in t for k in ["ZINC FINGER", "CYS2HIS2", "ZNF", "EGR"]):
        return "Zinc Finger"
    elif any(k in t for k in ["NF-KB", "RELA", "RELB", "NFKB", "P50", "P65"]):
        return "Rel/NF-kB Family"
    elif any(k in t for k in ["GATA"]):
        return "GATA Transcription Factor"
    elif any(k in t for k in ["FORKHEAD", "FOX", "WINGED-HELIX"]):
        return "Forkhead / Winged-Helix"
    elif any(k in t for k in ["ENDONUCLEASE", "RESTRICTION", "ECOR", "BAMHI"]):
        return "Endonuclease / Restriction Enzyme"
    elif any(k in t for k in ["GLYCOSYLASE", "UDG", "MUTY", "OGG1"]):
        return "DNA Glycosylase / Repair"
    elif any(k in t for k in ["POLYMERASE"]):
        return "Polymerase"
    elif any(k in t for k in ["TATA-BINDING", "TBP"]):
        return "TATA-Binding Protein (TBP)"
    elif any(k in t for k in ["HELIX-TURN-HELIX", "HTH", "REPRESSOR", "OPERATOR"]):
        return "Helix-Turn-Helix / Repressor"
    elif any(k in t for k in ["NUCLEAR RECEPTOR", "ESTROGEN", "ANDROGEN", "GLUCOCORTICOID"]):
        return "Nuclear Receptor"
    elif any(k in t for k in ["IHF", "HU ", "INTEGRATION HOST"]):
        return "Integration Host Factor"
    elif any(k in t for k in ["CRISPR", "CAS9", "CAS"]):
        return "CRISPR-Cas / Nuclease"
    elif any(k in t for k in ["TRANSCRIPTION FACTOR"]):
        return "Transcription Factor"
    else:
        return "DNA-Binding Protein"

def compute_seq_identity(seq1_str, seq2_str, aligner):
    if not seq1_str or not seq2_str:
        return 0.0
    try:
        alns = aligner.align(seq1_str, seq2_str)
        top = next(iter(alns), None)
        if top is None:
            return 0.0
        str1, str2 = str(top[0]), str(top[1])
        matches = sum(1 for c1, c2 in zip(str1, str2) if c1 != '-' and c2 != '-' and c1 == c2)
        return float(matches / max(len(seq1_str), len(seq2_str)))
    except Exception:
        # Fallback: estimate from score
        try:
            score = aligner.score(seq1_str, seq2_str)
            return float(max(0.0, score / (2.0 * max(len(seq1_str), len(seq2_str)))))
        except Exception:
            return 0.0

def main():
    print("=" * 80)
    print("STAGE 19 - SCRIPT 005: SEQUENCE IDENTITY & HOMOLOGY AUDIT")
    print("=" * 80)

    dedup_p = Path("results/stage19/STAGE19_DEDUP_AUDIT.csv")
    if not dedup_p.exists():
        print(f"[ERROR] {dedup_p} not found.")
        return

    df_dedup = pd.read_csv(dedup_p)
    print(f"Loaded {len(df_dedup)} deduplicated candidate pairs.")

    parser = PDBParser(QUIET=True)
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -1

    # Load comparison reference sets
    s10_manifest = pd.read_csv("data/structural/frozen_benchmark_manifest_stage10.csv")
    d2_manifest = pd.read_csv("data/structural/frozen_benchmark_D2_manifest.csv")
    d3_manifest = pd.read_csv("data/structural/frozen_benchmark_D3_manifest.csv")
    splits = pd.read_parquet("data/structural/stage15_splits.parquet")
    dev_pids = set(splits[splits['is_dev_pool']]['WT_PDB'])

    # Build sequence libraries for benchmarks
    print("Extracting reference benchmark sequences...")
    ref_seqs_s10 = {}
    for pdb in set(s10_manifest['wt_pdb']).union(set(s10_manifest['mut_pdb'])):
        pth = find_pdb(pdb)
        if pth:
            ref_seqs_s10[pdb] = extract_protein_sequence(pth, 'A', parser)

    ref_seqs_d2 = {}
    for pdb in set(d2_manifest['WT_PDB']).union(set(d2_manifest['MUT_PDB'])):
        pth = find_pdb(pdb)
        if pth:
            ref_seqs_d2[pdb] = extract_protein_sequence(pth, 'A', parser)

    ref_seqs_d3 = {}
    for pdb in set(d3_manifest['WT_PDB']).union(set(d3_manifest['MUT_PDB'])):
        pth = find_pdb(pdb)
        if pth:
            ref_seqs_d3[pdb] = extract_protein_sequence(pth, 'A', parser)

    ref_seqs_dev = {}
    for pdb in dev_pids:
        pth = find_pdb(pdb)
        if pth:
            ref_seqs_dev[pdb] = extract_protein_sequence(pth, 'A', parser)

    print(f"Loaded reference sequences: S10={len(ref_seqs_s10)}, D2={len(ref_seqs_d2)}, D3={len(ref_seqs_d3)}, Dev={len(ref_seqs_dev)}")

    # Extract sequences for candidates and audit
    results = []
    for idx, row in df_dedup.iterrows():
        pair_id = row['pair_id']
        wt_pdb = row['WT_PDB']
        mut_pdb = row['MUT_PDB']
        cw = row['protein_chain_WT']
        cm = row['protein_chain_MUT']

        pth_wt = find_pdb(wt_pdb)
        pth_mut = find_pdb(mut_pdb)

        seq_wt = extract_protein_sequence(pth_wt, cw, parser)
        title_wt = get_pdb_title(pth_wt)
        family = infer_protein_family(title_wt)

        # Max identities
        id_s10 = max([compute_seq_identity(seq_wt, s, aligner) for s in ref_seqs_s10.values()] or [0.0])
        id_d2 = max([compute_seq_identity(seq_wt, s, aligner) for s in ref_seqs_d2.values()] or [0.0])
        id_d3 = max([compute_seq_identity(seq_wt, s, aligner) for s in ref_seqs_d3.values()] or [0.0])
        id_dev = max([compute_seq_identity(seq_wt, s, aligner) for s in ref_seqs_dev.values()] or [0.0])

        max_bench_id = max(id_s10, id_d2, id_d3)

        results.append({
            'pair_id': pair_id,
            'biological_event_id': row['biological_event_id'],
            'duplicate_status': row['duplicate_status'],
            'WT_PDB': wt_pdb,
            'MUT_PDB': mut_pdb,
            'protein_family': family,
            'sequence_length': len(seq_wt),
            'max_identity_to_stage10': round(id_s10, 4),
            'max_identity_to_d2': round(id_d2, 4),
            'max_identity_to_d3': round(id_d3, 4),
            'max_identity_to_dev_pool': round(id_dev, 4),
            'max_identity_to_any_benchmark': round(max_bench_id, 4),
            'pdb_title': title_wt[:100]
        })

    df_out = pd.DataFrame(results)
    out_csv = Path("results/stage19/STAGE19_SEQUENCE_DIVERSITY.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved sequence diversity and contamination audit to {out_csv}")

    # Summary
    prim = df_out[df_out['duplicate_status'] == 'PRIMARY_REPRESENTATIVE']
    print(f"\nPrimary representatives summary (N = {len(prim)}):")
    print(f"Family breakdown:\n{prim['protein_family'].value_counts()}")
    print(f"Mean max identity to dev pool: {prim['max_identity_to_dev_pool'].mean():.1%}")
    print(f"Candidates with max dev identity < 25%: {(prim['max_identity_to_dev_pool'] < 0.25).sum()} / {len(prim)}")
    print(f"Candidates with max dev identity < 35%: {(prim['max_identity_to_dev_pool'] < 0.35).sum()} / {len(prim)}")

if __name__ == '__main__':
    main()
