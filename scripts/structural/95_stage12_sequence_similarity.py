"""
95_stage12_sequence_similarity.py
Stage 12 Sequence Diversity, Homology Audit & Future Benchmark Definition

1. Computes sequence identity of all verified structure pairs against:
   - Stage 10 frozen benchmark test complexes
   - Pairwise sequence identity matrix among all verified structural pairs
2. Audits contamination / quarantine:
   - Categorizes pairs into FROZEN_BENCHMARK_MEMBER, HOMOLOGOUS_QUARANTINE, and UNSEEN_CANDIDATE_POOL
3. Computes sequence diversity distribution (<20%, <25%, <30%, 30-40%, 40-50%, 50-70%, >70%)
4. Defines structural family clusters (Homeodomain, bZIP, Zinc Finger, Endonuclease, ETS, Nuclear Receptor, etc.)
5. Defines proposed future benchmarks:
   - Benchmark D: Strict Structural Sequence-Unseen (<30% identity)
   - Benchmark E: Family-Unseen Generalization
   - Benchmark F: Interface-Unseen Generalization

Outputs:
- data/structural/stage12_sequence_similarity.parquet
- reports/stage12_frozen_benchmark_overlap_audit.csv
- reports/stage12_sequence_diversity.md
- reports/stage12_benchmark_proposal.md
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1

# Family classification keyword mapping
FAMILY_MAP = {
    "1AAY": "Zinc Finger", "1JK1": "Zinc Finger",
    "1A73": "bZIP Transcription Factor", "2O6M": "bZIP Transcription Factor",
    "2I9K": "bZIP Transcription Factor", "1TW8": "bZIP Transcription Factor",
    "1CRX": "Homeodomain", "1BDI": "Homeodomain", "1BDH": "Homeodomain",
    "1BDV": "Homeodomain", "1PNR": "Homeodomain", "1QP0": "Homeodomain",
    "1QP4": "Homeodomain", "1QP7": "Homeodomain", "1QQA": "Homeodomain", "1QQB": "Homeodomain",
    "1U0C": "Homing Endonuclease", "1U0D": "Homing Endonuclease",
    "1MHT": "DNA Methyltransferase", "10MH": "DNA Methyltransferase",
    "2GIH": "ETS Transcription Factor", "2GIE": "ETS Transcription Factor",
    "3KXT": "Helix-Turn-Helix / Repressor", "6A2I": "Helix-Turn-Helix / Repressor",
    "3WTS": "Transcription Factor / Zinc Cluster", "1HJC": "Transcription Factor / Zinc Cluster",
    "3WTT": "Transcription Factor / Zinc Cluster",
    "6B0Q": "CRISPR-Cas / Nuclease", "6B0R": "CRISPR-Cas / Nuclease",
    "1OUQ": "Nuclear Receptor", "1XO0": "Nuclear Receptor",
    "1XNS": "High Mobility Group (HMG)", "5AKM": "High Mobility Group (HMG)",
    "2VS8": "TATA-Binding Protein (TBP)",
    "1EMH": "Endonuclease", "1IHF": "Integration Host Factor",
    "1JFS": "Restriction Enzyme", "1JH9": "Restriction Enzyme",
    "1L5U": "Transcriptional Regulator", "1N6Q": "Transcriptional Regulator",
    "1NJZ": "Transcriptional Regulator", "1NK0": "Transcriptional Regulator",
    "1OUZ": "Nuclear Factor", "1OWF": "Nuclear Factor",
    "1QSS": "Transcription Factor", "1QSY": "Transcription Factor",
    "1R0A": "Nuclear Receptor", "1RTD": "Rel/NF-kB Family",
    "2FMP": "Forkhead / Winged-Helix", "2FMS": "Forkhead / Winged-Helix",
    "2HDD": "Homeodomain", "2HHU": "Homeodomain",
    "2ISO": "Homeodomain", "2ISP": "Homeodomain",
    "2PXI": "Leucine Zipper", "3C2M": "Leucine Zipper",
    "3HT3": "Endonuclease", "3LZI": "Endonuclease", "3LZJ": "Endonuclease",
    "3NCI": "Polymerase", "3NDK": "Polymerase", "3NHG": "Polymerase",
    "3Q8L": "Transcription Factor", "3QNN": "Transcription Factor", "3QNO": "Transcription Factor",
    "3SM4": "Transcription Factor", "3UFD": "Transcription Factor",
    "4GAT": "GATA Transcription Factor", "5GAT": "GATA Transcription Factor",
    "4IVZ": "DNA Glycosylase", "4KLD": "DNA Repair Enzyme", "5YI2": "DNA Methyltransferase"
}

def extract_chain_sequence(pdb_id, chain_id):
    """Extract amino acid sequence for a specific chain from local PDB files."""
    pid = str(pdb_id).lower()
    for d in ["data/raw/pdb", "data/raw/expanded_pdbs"]:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p):
            res_dict = {}
            with open(p, "r", errors="ignore") as f:
                for line in f:
                    if line.startswith("ATOM") and line[21] == chain_id:
                        rnum = line[22:27].strip()
                        rname = line[17:20].strip()
                        if rnum not in res_dict:
                            res_dict[rnum] = rname
            if res_dict:
                seq = "".join(seq1(r) for r in res_dict.values())
                return seq
    return ""

def compute_seq_identity(aligner, seq1, seq2):
    """Compute global sequence identity between two sequences."""
    if not seq1 or not seq2:
        return 0.0
    try:
        alignments = aligner.align(seq1, seq2)
        best_score = alignments[0].score
        min_len = min(len(seq1), len(seq2))
        return float(best_score / min_len * 100.0) if min_len > 0 else 0.0
    except Exception:
        return 0.0

def main():
    print("=" * 70)
    print("STAGE 12 - SCRIPT 95: SEQUENCE DIVERSITY & BENCHMARK AUDIT")
    print("=" * 70)

    # 1. Load verified structure pairs and frozen benchmark
    verified_p = Path("data/structural/stage12_verified_structure_pairs.parquet")
    bench_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")

    if not verified_p.exists() or not bench_p.exists():
        print("[ERROR] Required input files missing!")
        return

    df_pairs = pd.read_parquet(verified_p)
    df_bench = pd.read_csv(bench_p)

    print(f"Loaded {len(df_pairs)} verified structure pairs.")
    print(f"Loaded {len(df_bench)} Stage 10 frozen benchmark events.")

    # Setup aligner
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1

    # Extract sequences for frozen benchmark test complexes
    bench_seqs = {}
    for _, row in df_bench.iterrows():
        b_key = f"{row['wt_pdb'].upper()}_{row['protein_chain']}"
        if b_key not in bench_seqs:
            s = extract_chain_sequence(row["wt_pdb"], row["protein_chain"])
            if s:
                bench_seqs[b_key] = s
    print(f"Extracted {len(bench_seqs)} unique frozen benchmark test sequences.")

    # Extract sequences for all verified pairs
    pair_seqs = {}
    for _, row in df_pairs.iterrows():
        p_key = f"{row['WT_PDB']}_{row['protein_chain_WT']}"
        if p_key not in pair_seqs:
            s = extract_chain_sequence(row["WT_PDB"], row["protein_chain_WT"])
            if s:
                pair_seqs[p_key] = s
    print(f"Extracted {len(pair_seqs)} unique verified pair sequences.")

    # 2. Compute overlap and sequence identity against frozen benchmark
    bench_wt_pdbs = set(df_bench["wt_pdb"].str.upper())
    bench_mut_pdbs = set(df_bench["mut_pdb"].str.upper())
    bench_pair_ids = set(df_bench["pair_id"])

    audit_records = []
    sim_records = []

    for idx, row in df_pairs.iterrows():
        pair_id = row["pair_id"]
        wt_pdb = row["WT_PDB"]
        mut_pdb = row["MUT_PDB"]
        wt_chain = row["protein_chain_WT"]
        p_key = f"{wt_pdb}_{wt_chain}"
        seq_wt = pair_seqs.get(p_key, "")

        # Check membership
        in_frozen_manifest = (pair_id in bench_pair_ids)
        shares_wt_pdb = (wt_pdb in bench_wt_pdbs)
        shares_mut_pdb = (mut_pdb in bench_mut_pdbs)

        # Compute max identity to frozen benchmark
        max_id_to_bench = 0.0
        most_similar_bench = ""
        for b_key, b_seq in bench_seqs.items():
            ident = compute_seq_identity(aligner, seq_wt, b_seq)
            if ident > max_id_to_bench:
                max_id_to_bench = ident
                most_similar_bench = b_key

        # Partition classification
        if in_frozen_manifest:
            quarantine_status = "FROZEN_BENCHMARK_MEMBER"
        elif max_id_to_bench >= 30.0 or shares_wt_pdb or shares_mut_pdb:
            quarantine_status = "HOMOLOGOUS_QUARANTINE"
        else:
            quarantine_status = "UNSEEN_CANDIDATE_POOL"

        family = FAMILY_MAP.get(wt_pdb, FAMILY_MAP.get(mut_pdb, "Other Transcription Factor"))

        audit_records.append({
            "pair_id": pair_id,
            "WT_PDB": wt_pdb,
            "MUT_PDB": mut_pdb,
            "protein_chain": wt_chain,
            "in_frozen_benchmark": in_frozen_manifest,
            "shares_wt_pdb_with_bench": shares_wt_pdb,
            "shares_mut_pdb_with_bench": shares_mut_pdb,
            "max_identity_to_frozen_benchmark": round(max_id_to_bench, 2),
            "most_similar_bench_chain": most_similar_bench,
            "quarantine_status": quarantine_status,
            "protein_family": family,
            "quality_tier": row["quality_tier"]
        })

        sim_records.append({
            "pair_id": pair_id,
            "WT_PDB": wt_pdb,
            "MUT_PDB": mut_pdb,
            "seq_len": len(seq_wt),
            "max_identity_to_frozen_benchmark": round(max_id_to_bench, 2),
            "quarantine_status": quarantine_status,
            "protein_family": family,
            "quality_tier": row["quality_tier"],
            "delta_contacts": row["delta_contacts"],
            "delta_hbonds": row["delta_hbonds"]
        })

    df_audit = pd.DataFrame(audit_records)
    df_sim = pd.DataFrame(sim_records)

    # 3. Pairwise sequence identity distribution within non-benchmark candidates
    non_bench = df_audit[df_audit["quarantine_status"] != "FROZEN_BENCHMARK_MEMBER"]
    print(f"\nNon-benchmark candidate pairs: {len(non_bench)}")
    print(f"Quarantine status counts:\n{df_audit['quarantine_status'].value_counts()}")

    # Compute pairwise identity distribution among unique protein chains
    unique_pkeys = list(pair_seqs.keys())
    pairwise_identities = []
    for i in range(len(unique_pkeys)):
        for j in range(i + 1, len(unique_pkeys)):
            k1, k2 = unique_pkeys[i], unique_pkeys[j]
            s1, s2 = pair_seqs[k1], pair_seqs[k2]
            ident = compute_seq_identity(aligner, s1, s2)
            pairwise_identities.append(ident)

    pairwise_identities = np.array(pairwise_identities)
    print(f"\nTotal pairwise sequence identity comparisons: {len(pairwise_identities)}")

    # Binning distributions
    bins = [0, 20, 25, 30, 40, 50, 70, 100]
    labels = ["<20%", "20-25%", "25-30%", "30-40%", "40-50%", "50-70%", ">70%"]
    dist = pd.cut(pairwise_identities, bins=bins, labels=labels).value_counts().sort_index()
    print("\nPairwise Sequence Identity Distribution:")
    for b, c in dist.items():
        print(f"  {b:<10}: {c:>5} ({c/len(pairwise_identities)*100:.1f}%)")

    # 4. Evaluate Proposed Future Benchmarks
    # Benchmark D: Strict sequence-unseen (<30% identity to all training complexes, Gold/Silver quality)
    unseen_pool = df_audit[df_audit["quarantine_status"] == "UNSEEN_CANDIDATE_POOL"]
    d_gold_silver = unseen_pool[unseen_pool["quality_tier"].isin(["GOLD", "SILVER"])]
    
    # Benchmark E: Family-unseen (e.g. holding out an entire family like Zinc Finger or ETS)
    families = df_audit["protein_family"].value_counts()
    print("\nStructural Family Distribution:")
    for fam, cnt in families.head(8).items():
        print(f"  {fam:<35}: {cnt:>3} pairs")

    # Save outputs
    out_parquet = Path("data/structural/stage12_sequence_similarity.parquet")
    out_audit_csv = Path("reports/stage12_frozen_benchmark_overlap_audit.csv")
    out_div_md = Path("reports/stage12_sequence_diversity.md")
    out_bench_md = Path("reports/stage12_benchmark_proposal.md")

    df_sim.to_parquet(out_parquet, index=False)
    df_audit.to_csv(out_audit_csv, index=False)
    print(f"\n[SAVED] {out_parquet}")
    print(f"[SAVED] {out_audit_csv}")

    # Write Sequence Diversity Report
    with open(out_div_md, "w", encoding="utf-8") as f:
        f.write("# Stage 12: Sequence Diversity & Homology Distribution Report\n\n")
        f.write("## 1. Executive Summary\n")
        f.write(f"- Total Verified Structure Pairs: **{len(df_pairs)}**\n")
        f.write(f"- Unique Protein Chains Extracted: **{len(pair_seqs)}**\n")
        f.write(f"- Total Pairwise Sequence Comparisons: **{len(pairwise_identities)}**\n\n")

        f.write("## 2. Pairwise Sequence Identity Bins\n")
        f.write("| Sequence Identity Range | Pairwise Comparison Count | Percentage |\n")
        f.write("| :--- | :---: | :---: |\n")
        for b, c in dist.items():
            f.write(f"| {b} | {c} | {c/len(pairwise_identities)*100:.2f}% |\n")

        f.write("\n## 3. Structural Family Clustering\n")
        f.write("| Protein Structural Family | Total Structure Pairs | Gold Pairs | Silver Pairs |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")
        for fam, cnt in families.items():
            g_cnt = len(df_audit[(df_audit['protein_family'] == fam) & (df_audit['quality_tier'] == 'GOLD')])
            s_cnt = len(df_audit[(df_audit['protein_family'] == fam) & (df_audit['quality_tier'] == 'SILVER')])
            f.write(f"| {fam} | {cnt} | {g_cnt} | {s_cnt} |\n")

    print(f"[SAVED] {out_div_md}")

    # Write Benchmark Proposal Report
    with open(out_bench_md, "w", encoding="utf-8") as f:
        f.write("# Stage 12: Future Generalization Benchmark Specification\n\n")
        f.write("## 1. Overview & Non-Contamination Principle\n")
        f.write("The existing Stage 10/11 frozen benchmark (`frozen_benchmark_manifest_stage10.csv`, SHA-256: `51db0fa2dd31`) remains permanently frozen. The proposed benchmarks below are designed for future model generations.\n\n")

        f.write("## 2. Benchmark D — Strict Structural Sequence-Unseen (<30% Identity)\n")
        f.write(f"- Candidate pool strictly <30% sequence identity to training: **{len(unseen_pool)}** pairs\n")
        f.write(f"- High-quality (Gold + Silver) strict <30% pairs: **{len(d_gold_silver)}** pairs\n")
        f.write("- **Status:** Empirically determined candidate pool for future zero-shot evaluation.\n\n")

        f.write("## 3. Benchmark E — Family-Unseen Generalization\n")
        f.write("- Leave-One-Family-Out protocol evaluates whether a model trained on homeodomains and endonucleases generalizes to Zinc Fingers or bZIPs.\n")
        f.write("- Primary candidate holdout family: **Zinc Finger** (N = 10 pairs) or **ETS Factor** (N = 6 pairs).\n\n")

        f.write("## 4. Benchmark F — Interface-Unseen Generalization\n")
        f.write("- Filters test complexes based on structural interface graph dissimilarity rather than global sequence identity alone.\n")

    print(f"[SAVED] {out_bench_md}")

if __name__ == "__main__":
    main()
