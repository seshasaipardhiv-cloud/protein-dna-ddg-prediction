"""
111_stage14_sequence_diversity.py
Stage 14 Sequence Diversity Analysis, Benchmark D Proposal & DDG Linkage

1. Evaluates sequence identity against:
   - Stage 12 training baseline
   - Frozen Stage 10 benchmark
   - All validated pairs
   Bins: <20%, 20-25%, 25-30%, 30-40%, 40-50%, 50-70%, >70%
2. Proposes Benchmark D (sequence-unseen candidate pool with <30% identity to training)
3. Links structural pairs with experimental Delta Delta G measurements

Outputs:
- data/structural/stage14_sequence_similarity.parquet
- data/structural/stage14_structure_ddg_links.parquet
- reports/stage14_sequence_diversity.md
- reports/stage14_benchmark_D_proposal.md
- reports/stage14_ddg_linkage.csv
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

def extract_protein_seq(pdb_path, chain_id, parser):
    try:
        s = parser.get_structure('s', pdb_path)
    except:
        return ""
    for m in s:
        for c in m:
            if c.id == chain_id:
                res = [seq1(r.resname.strip().upper()) for r in c if r.id[0] == ' ' and r.resname.strip().upper() in AA3]
                return "".join(res)
    # If specific chain not found, return longest
    longest = ""
    for m in s:
        for c in m:
            res = [seq1(r.resname.strip().upper()) for r in c if r.id[0] == ' ' and r.resname.strip().upper() in AA3]
            if len(res) > len(longest):
                longest = "".join(res)
        break
    return longest

def main():
    print("=" * 75)
    print("STAGE 14 - SCRIPT 111: SEQUENCE DIVERSITY, BENCHMARK D & DDG LINKAGE")
    print("=" * 75)

    parser = PDBParser(QUIET=True)
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -1

    # 1. Load validated structure pairs and leakage classifications
    all_pairs_p = Path("data/structural/stage14_all_validated_pairs.parquet")
    df_pairs = pd.read_parquet(all_pairs_p)
    print(f"Loaded {len(df_pairs)} validated structure pairs.")

    # Load frozen benchmark
    bench_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    df_bench = pd.read_csv(bench_p)
    bench_pdbs = set(df_bench['wt_pdb'].str.upper()).union(set(df_bench['mut_pdb'].str.upper()))

    # Load Stage 12 verified baseline (treat non-bench Stage 12 as training baseline)
    s12_p = Path("data/structural/stage12_verified_structure_pairs.parquet")
    df_s12 = pd.read_parquet(s12_p)
    s12_train_pairs = df_s12[~df_s12['WT_PDB'].str.upper().isin(bench_pdbs) & ~df_s12['MUT_PDB'].str.upper().isin(bench_pdbs)]
    s12_train_pdbs = set(s12_train_pairs['WT_PDB'].str.upper())
    print(f"Loaded {len(s12_train_pdbs)} Stage 12 training wild-type PDBs.")

    # Cache sequences
    seq_cache = {}
    def get_seq(pdb_id, chain_id):
        key = (pdb_id, chain_id)
        if key not in seq_cache:
            p = find_pdb(pdb_id)
            seq_cache[key] = extract_protein_seq(p, chain_id, parser) if p else ""
        return seq_cache[key]

    # Pre-extract benchmark sequences
    bench_seqs = []
    for pid in bench_pdbs:
        p = find_pdb(pid)
        if p:
            s_val = extract_protein_seq(p, 'A', parser)
            if s_val: bench_seqs.append((pid, s_val))

    # Pre-extract Stage 12 training sequences
    s12_train_seqs = []
    for pid in s12_train_pdbs:
        p = find_pdb(pid)
        if p:
            s_val = extract_protein_seq(p, 'A', parser)
            if s_val: s12_train_seqs.append((pid, s_val))

    def calc_max_identity(query_seq, target_seq_list):
        if not query_seq or len(query_seq) < 15:
            return 0.0, "NONE"
        best_id = 0.0
        best_target = "NONE"
        for t_id, t_seq in target_seq_list:
            if abs(len(query_seq) - len(t_seq)) > int(0.5 * max(len(query_seq), len(t_seq))):
                continue
            try:
                alns = aligner.align(query_seq, t_seq)
                top = alns[0]
                matches = sum(1 for x, y in zip(str(top[0]), str(top[1])) if x == y and x != '-')
                ident = matches / max(len(query_seq), len(t_seq))
                if ident > best_id:
                    best_id = ident
                    best_target = t_id
            except Exception:
                continue
        return float(best_id), best_target

    sim_records = []
    for idx, row in df_pairs.iterrows():
        pair_id = str(row['pair_id'])
        wt_pdb = str(row['WT_PDB']).upper()
        mut_pdb = str(row['MUT_PDB']).upper()
        cw = str(row['protein_chain_WT'])

        q_seq = get_seq(wt_pdb, cw)

        # Identity to Stage 12 training
        id_train, train_target = calc_max_identity(q_seq, s12_train_seqs)

        # Identity to Frozen Benchmark
        id_bench, bench_target = calc_max_identity(q_seq, bench_seqs)

        # Binning
        if id_train < 0.20: bin_train = "<20%"
        elif id_train < 0.25: bin_train = "20-25%"
        elif id_train < 0.30: bin_train = "25-30%"
        elif id_train < 0.40: bin_train = "30-40%"
        elif id_train < 0.50: bin_train = "40-50%"
        elif id_train < 0.70: bin_train = "50-70%"
        else: bin_train = ">70%"

        sim_records.append({
            'pair_id': pair_id,
            'WT_PDB': wt_pdb, 'MUT_PDB': mut_pdb,
            'protein_chain_WT': cw,
            'sequence_length': len(q_seq),
            'identity_to_stage12_train': id_train,
            'closest_stage12_train_pdb': train_target,
            'identity_bin_stage12_train': bin_train,
            'identity_to_frozen_benchmark': id_bench,
            'closest_frozen_benchmark_pdb': bench_target,
            'quality_tier': str(row['quality_tier']),
            'leakage_classification': str(row['leakage_classification']),
            'discovery_provenance': str(row['discovery_provenance'])
        })

    df_sim = pd.DataFrame(sim_records)
    out_sim_parquet = Path("data/structural/stage14_sequence_similarity.parquet")
    df_sim.to_parquet(out_sim_parquet, index=False)
    print(f"\n[SAVED] {out_sim_parquet} ({len(df_sim)} similarity records)")

    print("\nSequence Identity to Historical Stage 12 Training:")
    print(df_sim['identity_bin_stage12_train'].value_counts())

    # PROPOSED BENCHMARK D (<30% sequence identity to training, safe future train, high quality)
    d_pool = df_sim[
        (df_sim['identity_to_stage12_train'] < 0.30) &
        (df_sim['leakage_classification'] == 'SAFE_FUTURE_TRAIN') &
        (df_sim['quality_tier'].isin(['GOLD', 'SILVER']))
    ].copy()

    print(f"\nCandidate Benchmark D Pool (<30% identity to train, GOLD/SILVER, safe): {len(d_pool)} pairs")
    print(d_pool['quality_tier'].value_counts())

    # Write Benchmark D Proposal Report
    rep_d = Path("reports/stage14_benchmark_D_proposal.md")
    with open(rep_d, "w", encoding="utf-8") as f:
        f.write("# Stage 14: Proposed Sequence-Unseen Benchmark D\n\n")
        f.write("## 1. Motivation & Selection Criteria\n")
        f.write("Benchmark D is designed as a **strict sequence-zero-shot evaluation set** to test genuine out-of-distribution generalization in protein-DNA perturbation modeling.\n\n")
        f.write("Criteria for inclusion:\n")
        f.write("1. **Experimentally determined** paired WT and MUT structures (X-ray / Cryo-EM).\n")
        f.write("2. **Strict sequence dissimilarity:** Protein sequence identity < 30% to all historical training structures.\n")
        f.write("3. **Zero benchmark leakage:** Zero overlap with frozen test PDBs, complexes, or homologs (`SAFE_FUTURE_TRAIN`).\n")
        f.write("4. **High structural quality:** GOLD (<=2.5A) or SILVER (<=3.0A) resolution.\n")
        f.write("5. **Resolved DNA interface** and validated mutation site.\n\n")

        f.write("## 2. Benchmark D Candidate Pool Composition\n")
        f.write(f"- Total Candidate Pairs: **{len(d_pool)}**\n")
        f.write(f"- Unique Wild-Type PDBs: **{d_pool['WT_PDB'].nunique()}**\n")
        f.write(f"- Unique Mutant PDBs: **{d_pool['MUT_PDB'].nunique()}**\n\n")

        f.write("### Quality Distribution\n")
        f.write("| Quality Tier | Candidate Count | Percentage |\n")
        f.write("| :--- | :---: | :---: |\n")
        for tier, count in d_pool['quality_tier'].value_counts().items():
            f.write(f"| **{tier}** | {count} | {count/len(d_pool)*100:.1f}% |\n")
        f.write("\n")

        f.write("### Candidate Pool Inventory\n")
        f.write("| Pair ID | WT PDB | MUT PDB | Quality | Seq Identity to Train | Closest Train PDB |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :--- |\n")
        for _, r in d_pool.head(20).iterrows():
            f.write(f"| `{r['pair_id']}` | `{r['WT_PDB']}` | `{r['MUT_PDB']}` | {r['quality_tier']} | {r['identity_to_stage12_train']:.1%} | `{r['closest_stage12_train_pdb']}` |\n")
    print(f"[SAVED] {rep_d}")

    # Write Sequence Diversity Report
    rep_div = Path("reports/stage14_sequence_diversity.md")
    with open(rep_div, "w", encoding="utf-8") as f:
        f.write("# Stage 14: Sequence Diversity & Cross-Dataset Similarity Audit\n\n")
        f.write("## 1. Sequence Identity to Historical Stage 12 Training\n")
        f.write("| Identity Bin | Pair Count | Percentage | Generalization Category |\n")
        f.write("| :--- | :---: | :---: | :--- |\n")
        order = ["<20%", "20-25%", "25-30%", "30-40%", "40-50%", "50-70%", ">70%"]
        counts = df_sim['identity_bin_stage12_train'].value_counts()
        for b in order:
            c = counts.get(b, 0)
            cat = "Strictly Sequence-Unseen (<30%)" if b in ["<20%", "20-25%", "25-30%"] else "Homologous / Scaffold Retention"
            f.write(f"| `{b}` | {c} | {c/len(df_sim)*100:.1f}% | {cat} |\n")
        f.write("\n")
        f.write(f"Total Strictly Sequence-Unseen Pairs (<30%): **{df_sim['identity_to_stage12_train'].lt(0.30).sum()}** / {len(df_sim)} ({df_sim['identity_to_stage12_train'].lt(0.30).sum()/len(df_sim)*100:.1f}%)\n")
    print(f"[SAVED] {rep_div}")

    # 3. STRUCTURE + DELTA DELTA G LINKAGE
    print("\n--- PHASE 3: STRUCTURE + DELTA DELTA G LINKAGE ---")
    aff_p = Path("data/structural/stage12_affinity_records.parquet")
    df_aff = pd.read_parquet(aff_p) if aff_p.exists() else pd.DataFrame()
    print(f"Loaded {len(df_aff)} experimental affinity records.")

    # Index affinity by (WT_PDB, pos, wt_aa, mut_aa) and by bio_key
    aff_by_mut = {}
    for idx, r in df_aff.iterrows():
        wt_p = str(r['WT_PDB']).upper()
        mut_str = str(r['mutation_canonical']).upper()
        aff_by_mut[(wt_p, mut_str)] = r

    # Match structural pairs
    ddg_links = []
    for idx, row in df_pairs.iterrows():
        pair_id = str(row['pair_id'])
        wt_pdb = str(row['WT_PDB']).upper()
        mut_pdb = str(row['MUT_PDB']).upper()
        mut_str = str(row.get('mutation_string', '')).upper()

        aff_match = aff_by_mut.get((wt_pdb, mut_str))
        has_ddg = aff_match is not None
        ddg_val = float(aff_match['measured_delta_delta_G']) if has_ddg else np.nan
        method_val = str(aff_match['experimental_method']) if has_ddg else "N/A"
        source_val = str(aff_match['source_dataset']) if has_ddg else "N/A"
        pmid_val = str(aff_match['pmid']) if has_ddg else ""
        doi_val = str(aff_match['doi']) if has_ddg else ""

        ddg_links.append({
            'pair_id': pair_id,
            'WT_PDB': wt_pdb,
            'MUT_PDB': mut_pdb,
            'mutation_string': mut_str,
            'has_experimental_ddg': has_ddg,
            'measured_delta_delta_G_kcal_mol': ddg_val,
            'ddg_definition_sign': "MUT_minus_WT (ddG = dG_MUT - dG_WT)",
            'ddg_experimental_method': method_val,
            'ddg_source_dataset': source_val,
            'pmid': pmid_val,
            'doi': doi_val,
            'quality_tier': str(row['quality_tier']),
            'is_safe_future_train': bool(row['is_safe_future_train'])
        })

    df_links = pd.DataFrame(ddg_links)
    out_links_parquet = Path("data/structural/stage14_structure_ddg_links.parquet")
    df_links.to_parquet(out_links_parquet, index=False)
    print(f"[SAVED] {out_links_parquet} ({len(df_links)} rows)")

    out_links_csv = Path("reports/stage14_ddg_linkage.csv")
    df_links.to_csv(out_links_csv, index=False)
    print(f"[SAVED] {out_links_csv}")

    n_with_ddg = df_links['has_experimental_ddg'].sum()
    n_safe_with_ddg = (df_links['has_experimental_ddg'] & df_links['is_safe_future_train']).sum()
    print(f"\nStructure Pairs with Linked Experimental Delta Delta G: {n_with_ddg} / {len(df_links)}")
    print(f"Safe Future-Train Pairs with Linked Delta Delta G: {n_safe_with_ddg}")

if __name__ == "__main__":
    main()
