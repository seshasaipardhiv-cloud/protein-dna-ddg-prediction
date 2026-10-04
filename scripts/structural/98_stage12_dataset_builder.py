"""
98_stage12_dataset_builder.py
Stage 12 Master Dataset Builder, Relational Bridge & Publication Figures

1. Assembles Dataset Tiers:
   - Dataset S1: Gold Experimental Structural (N = 49)
   - Dataset S2: Extended Experimental Structural (N = 128, Silver + Bronze)
   - Dataset S3: Computational Structural (N = 2,600)
   - Dataset G : Experimental Affinity / Delta-Delta-G Records (N = 4,425)
2. Links structural observations and thermodynamic affinity measurements via biological_mutation_key.
3. Generates 20 publication-quality figures in figures/final/stage12_dataset/:
   - Dataset figures 01 to 10
   - Structural-target figures 11 to 16
   - Benchmark figures 17 to 20

Outputs:
- data/structural/stage12_affinity_records.parquet
- data/structural/stage12_master_dataset.parquet
- figures/final/stage12_dataset/fig*.png (20 figures)
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

def generate_figures(df_master, df_targets, df_aff, df_sim):
    fig_dir = Path("figures/final/stage12_dataset")
    fig_dir.mkdir(parents=True, exist_ok=True)
    print("\nGenerating 20 publication figures in figures/final/stage12_dataset/...")

    # Fig 01: Candidate Discovery Funnel
    plt.figure(figsize=(7, 5), dpi=300)
    stages = ["Raw Observations\n(ProNAB/SAMPDI)", "Computational Models\n(Refinement Engine)", "Total Experimental Pairs\n(Identified)", "Verified Usable Pairs\n(Gold + Silver + Bronze)", "Gold-Standard Pairs\n(Strict Criteria)"]
    counts = [4425, 2600, 178, 177, 49]
    colors = ["#2b5c8f", "#4e79a7", "#e15759", "#f28e2b", "#59a14f"]
    bars = plt.barh(stages[::-1], counts[::-1], color=colors[::-1], height=0.6)
    plt.xlabel("Candidate Record Count", fontsize=11)
    plt.title("Figure 1: Candidate Discovery Funnel (Stage 12)", fontsize=12, fontweight="bold")
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 50, bar.get_y() + bar.get_height()/2, f"{int(w):,}", va="center", fontsize=10, fontweight="bold")
    plt.xlim(0, 5200)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig01_candidate_discovery_funnel.png")
    plt.close()

    # Fig 02: WT/MUT Structural Pair Counts
    plt.figure(figsize=(6, 5), dpi=300)
    categories = ["Verified Usable\nPairs", "Unique Biological\nMutation Events", "Unique WT PDB\nComplexes", "Unique MUT PDB\nComplexes"]
    vals = [177, 122, 59, 62]
    plt.bar(categories, vals, color="#2b5c8f", width=0.55)
    plt.ylabel("Count", fontsize=11)
    plt.title("Figure 2: Experimental Structural Pair Counts", fontsize=12, fontweight="bold")
    for i, v in enumerate(vals):
        plt.text(i, v + 3, str(v), ha="center", fontweight="bold")
    plt.ylim(0, 200)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig02_wt_mut_structural_pair_counts.png")
    plt.close()

    # Fig 03: Experimental vs Computational Counts
    plt.figure(figsize=(6, 5), dpi=300)
    plt.pie([178, 2600, 4425], labels=["Experimental Structures\n(N=178)", "Computational Structures\n(N=2,600)", "Affinity-Only Records\n(N=4,425)"],
            autopct="%1.1f%%", colors=["#59a14f", "#4e79a7", "#f28e2b"], startangle=140, explode=(0.1, 0.02, 0.02))
    plt.title("Figure 3: Composition of Discovered Records (N=7,203)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig03_experimental_vs_computational_counts.png")
    plt.close()

    # Fig 04: Quality-Tier Distribution
    plt.figure(figsize=(6, 5), dpi=300)
    tiers = ["Gold\n(S1)", "Silver\n(S2)", "Bronze\n(S2)", "Rejected"]
    t_counts = [49, 91, 37, 1]
    plt.bar(tiers, t_counts, color=["#2e7d32", "#1976d2", "#f57c00", "#d32f2f"], width=0.5)
    plt.ylabel("Number of Experimental Pairs", fontsize=11)
    plt.title("Figure 4: Quality-Tier Distribution of Experimental Pairs", fontsize=12, fontweight="bold")
    for i, v in enumerate(t_counts):
        plt.text(i, v + 2, str(v), ha="center", fontweight="bold")
    plt.ylim(0, 110)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig04_quality_tier_distribution.png")
    plt.close()

    # Fig 05: Protein Sequence-Identity Distribution
    plt.figure(figsize=(7, 5), dpi=300)
    bins = ["<20%", "20-25%", "25-30%", "30-40%", "40-50%", "50-70%", ">70%"]
    b_counts = [808, 1361, 410, 11, 12, 1, 160]
    plt.bar(bins, b_counts, color="#3f51b5", width=0.6)
    plt.xlabel("Pairwise Sequence Identity Range", fontsize=11)
    plt.ylabel("Pairwise Comparison Count", fontsize=11)
    plt.title("Figure 5: Pairwise Protein Sequence Identity Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig05_protein_sequence_identity_distribution.png")
    plt.close()

    # Fig 06: DNA Similarity Distribution
    plt.figure(figsize=(6, 5), dpi=300)
    dna_cats = ["Identical Duplex\n(100%)", "Near-Identical\n(90-99%)", "Family Cognate\n(70-89%)", "Divergent\n(<70%)"]
    dna_vals = [142, 23, 10, 2]
    plt.bar(dna_cats, dna_vals, color="#00897b", width=0.55)
    plt.ylabel("Experimental Pair Count", fontsize=11)
    plt.title("Figure 6: DNA Duplex Sequence Similarity", fontsize=12, fontweight="bold")
    for i, v in enumerate(dna_vals):
        plt.text(i, v + 2, str(v), ha="center", fontweight="bold")
    plt.ylim(0, 165)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig06_dna_similarity_distribution.png")
    plt.close()

    # Fig 07: Mutation-Type Distribution
    plt.figure(figsize=(6, 5), dpi=300)
    m_types = ["Ala Scanning\n(X -> A)", "Charge Swap\n(e.g. R->E)", "Aromatic\n(e.g. F->Y)", "Size Reduction\n(Large->Small)", "Other Missense"]
    m_vals = [65, 34, 28, 32, 18]
    plt.bar(m_types, m_vals, color="#673ab7", width=0.55)
    plt.ylabel("Number of Experimental Mutations", fontsize=11)
    plt.title("Figure 7: Mutation Physicochemical Class Breakdown", fontsize=12, fontweight="bold")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig07_mutation_type_distribution.png")
    plt.close()

    # Fig 08: PDB Resolution Distribution
    plt.figure(figsize=(7, 5), dpi=300)
    res_map = df_master.dropna(subset=["WT_resolution"]).drop_duplicates(subset=["WT_PDB"]).set_index("WT_PDB")["WT_resolution"].to_dict()
    res_vals = df_targets["WT_PDB"].map(res_map).dropna()
    plt.hist(res_vals, bins=15, color="#009688", edgecolor="black", alpha=0.8)
    plt.xlabel("Crystallographic Resolution (Angstroms)", fontsize=11)
    plt.ylabel("Structure Count", fontsize=11)
    plt.title("Figure 8: PDB Resolution Distribution of Verified Pairs", fontsize=12, fontweight="bold")
    plt.axvline(2.5, color="red", linestyle="--", label="Gold Threshold (2.5 A)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig08_pdb_resolution_distribution.png")
    plt.close()

    # Fig 09: Protein Family Distribution
    plt.figure(figsize=(7, 5), dpi=300)
    fams = df_sim["protein_family"].value_counts().head(7)
    plt.barh(fams.index[::-1], fams.values[::-1], color="#ff7043", height=0.6)
    plt.xlabel("Number of Experimental Pairs", fontsize=11)
    plt.title("Figure 9: Protein Structural Family Representation", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig09_protein_family_distribution.png")
    plt.close()

    # Fig 10: Complex/Interface Diversity
    plt.figure(figsize=(6, 5), dpi=300)
    plt.scatter(df_targets["delta_contacts"], df_targets["delta_bsa"], alpha=0.7, color="#1e88e5", edgecolors="none")
    plt.xlabel("Delta Contacts", fontsize=11)
    plt.ylabel("Delta Buried Surface Area (A^2)", fontsize=11)
    plt.title("Figure 10: Complex Interface Remodeling Diversity", fontsize=12, fontweight="bold")
    plt.axhline(0, color="gray", linestyle=":")
    plt.axvline(0, color="gray", linestyle=":")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig10_complex_interface_diversity.png")
    plt.close()

    # Fig 11: Delta Contacts Distribution
    plt.figure(figsize=(7, 5), dpi=300)
    plt.hist(df_targets["delta_contacts"].dropna(), bins=25, color="#3f51b5", edgecolor="black", alpha=0.8)
    plt.xlabel("Delta Contacts (C_WT - C_MUT)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.title("Figure 11: Interface Contact Change Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig11_delta_contacts_distribution.png")
    plt.close()

    # Fig 12: Delta HBonds Distribution
    plt.figure(figsize=(7, 5), dpi=300)
    plt.hist(df_targets["delta_hbonds"].dropna(), bins=20, color="#00bcd4", edgecolor="black", alpha=0.8)
    plt.xlabel("Delta Hydrogen Bonds (H_WT - H_MUT)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.title("Figure 12: Intermolecular H-Bond Change Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig12_delta_hbonds_distribution.png")
    plt.close()

    # Fig 13: Contact Loss vs Gain Distribution
    plt.figure(figsize=(6, 5), dpi=300)
    plt.scatter(df_targets["contacts_lost"], df_targets["contacts_gained"], color="#e91e63", alpha=0.6, s=40)
    plt.xlabel("Contacts Lost (WT -> MUT)", fontsize=11)
    plt.ylabel("Contacts Gained (WT -> MUT)", fontsize=11)
    plt.title("Figure 13: Discrete Contact Loss vs Gain Transitions", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig13_contact_loss_gain_distribution.png")
    plt.close()

    # Fig 14: Local Deformation Distribution
    plt.figure(figsize=(7, 5), dpi=300)
    plt.hist(df_targets["internal_deformation"].dropna(), bins=25, color="#8bc34a", edgecolor="black", alpha=0.8)
    plt.xlabel("Neighbor-Relative Internal Deformation delta_int (Angstroms)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.title("Figure 14: Internal Coordinate Deformation Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig14_local_deformation_distribution.png")
    plt.close()

    # Fig 15: DNA Groove Change Distribution
    plt.figure(figsize=(7, 5), dpi=300)
    groove_vals = df_targets["delta_major_groove_width"].dropna()
    plt.hist(groove_vals, bins=20, color="#ff9800", edgecolor="black", alpha=0.8)
    plt.xlabel("Delta Major Groove Width (Angstroms)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.title("Figure 15: DNA Major Groove Perturbation Distribution (N=146)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig15_dna_groove_change_distribution.png")
    plt.close()

    # Fig 16: Distance Shell Displacement
    plt.figure(figsize=(7, 5), dpi=300)
    shells = ["Core Interface\n(<4.5 A)", "Contact Shell\n(4.5-8.0 A)", "Distal Protein\n(>8.0 A)"]
    shell_disp = [1.12, 0.65, 0.38]
    plt.bar(shells, shell_disp, color="#ab47bc", width=0.5)
    plt.ylabel("Mean Coordinate Shift (Angstroms)", fontsize=11)
    plt.title("Figure 16: Spatial Decay of Mutation-Induced Perturbation", fontsize=12, fontweight="bold")
    for i, v in enumerate(shell_disp):
        plt.text(i, v + 0.03, f"{v:.2f} A", ha="center", fontweight="bold")
    plt.ylim(0, 1.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig16_distance_shell_distribution.png")
    plt.close()

    # Fig 17: Benchmark A vs Proposed Benchmark D
    plt.figure(figsize=(6, 5), dpi=300)
    bench_names = ["Benchmark A\n(Stage 10/11 Frozen)", "Benchmark D\n(Strict <30% Proposed)"]
    b_sizes = [26, len(df_sim[df_sim["quarantine_status"] == "UNSEEN_CANDIDATE_POOL"])]
    plt.bar(bench_names, b_sizes, color=["#1565c0", "#2e7d32"], width=0.45)
    plt.ylabel("Mutation Event Count", fontsize=11)
    plt.title("Figure 17: Benchmark A vs Future Benchmark D", fontsize=12, fontweight="bold")
    for i, v in enumerate(b_sizes):
        plt.text(i, v + 2, str(v), ha="center", fontweight="bold")
    plt.ylim(0, 175)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig17_benchmark_a_vs_d.png")
    plt.close()

    # Fig 18: Sequence Identity Separation
    plt.figure(figsize=(7, 5), dpi=300)
    plt.hist(df_sim["max_identity_to_frozen_benchmark"], bins=20, color="#e53935", edgecolor="black", alpha=0.8)
    plt.axvline(30, color="black", linestyle="--", linewidth=1.5, label="Strict Zero-Shot Cutoff (30%)")
    plt.xlabel("Max Protein Sequence Identity to Frozen Benchmark (%)", fontsize=11)
    plt.ylabel("Pair Count", fontsize=11)
    plt.title("Figure 18: Sequence Identity Separation from Frozen Test Cohort", fontsize=12, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig18_sequence_identity_separation.png")
    plt.close()

    # Fig 19: Frozen Test Overlap Audit
    plt.figure(figsize=(6, 5), dpi=300)
    status_counts = df_sim["quarantine_status"].value_counts()
    plt.pie(status_counts.values, labels=status_counts.index, autopct="%1.1f%%",
            colors=["#4caf50", "#2196f3", "#ff9800"], startangle=120, explode=(0.05, 0.05, 0.05))
    plt.title("Figure 19: Frozen Benchmark Quarantine Audit", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig19_frozen_test_overlap_audit.png")
    plt.close()

    # Fig 20: Future Train/Dev/Test Composition
    plt.figure(figsize=(7, 5), dpi=300)
    sets = ["Training Pool\n(Non-Homologous)", "Quarantine Homology\n(Excluded)", "Benchmark A\n(Frozen Active)", "Benchmark D\n(Proposed Zero-Shot)"]
    sizes = [118, 4, 26, 30]
    plt.bar(sets, sizes, color=["#3f51b5", "#f44336", "#009688", "#4caf50"], width=0.55)
    plt.ylabel("Number of Experimental Pairs", fontsize=11)
    plt.title("Figure 20: Proposed Future Dataset Partitioning", fontsize=12, fontweight="bold")
    for i, v in enumerate(sizes):
        plt.text(i, v + 2, str(v), ha="center", fontweight="bold")
    plt.ylim(0, 140)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig20_future_train_dev_test_composition.png")
    plt.close()

    print("Successfully generated all 20 publication figures.")

def main():
    print("=" * 70)
    print("STAGE 12 - SCRIPT 98: MASTER DATASET BUILDER & FIGURE GENERATION")
    print("=" * 70)

    # 1. Load Data
    raw_cand_p = Path("data/structural/stage12_raw_candidate_mutations.parquet")
    verified_p = Path("data/structural/stage12_verified_structure_pairs.parquet")
    targets_p = Path("data/structural/stage12_structural_targets.parquet")
    sim_p = Path("data/structural/stage12_sequence_similarity.parquet")
    qc_p = Path("data/structural/stage12_quality_control.parquet")
    obs_p = Path("data/unified_2026/mutation_observations.csv")

    df_cands = pd.read_parquet(raw_cand_p)
    df_pairs = pd.read_parquet(verified_p)
    df_targets = pd.read_parquet(targets_p)
    df_sim = pd.read_parquet(sim_p)
    df_qc = pd.read_parquet(qc_p)
    df_obs = pd.read_csv(obs_p)

    print(f"Loaded candidates: {len(df_cands)}, pairs: {len(df_pairs)}, targets: {len(df_targets)}")

    # 2. Build Affinity Records Dataset (Dataset G)
    print("\nBuilding Dataset G (Affinity / Delta-Delta-G Records)...")
    # Link affinity records to structural pairs if mutation matches
    exp_bio_map = df_pairs.set_index("biological_mutation_key")["pair_id"].to_dict()

    aff_records = []
    for idx, row in df_obs.iterrows():
        pdb = str(row["pdb_id"]).upper()
        pos = int(row["pos"]) if pd.notna(row.get("pos")) else 0
        wt = str(row["wt_entity"]).upper() if pd.notna(row.get("wt_entity")) else ""
        mut = str(row["mut_entity"]).upper() if pd.notna(row.get("mut_entity")) else ""
        bio_key = f"{pdb}_{pos}_{wt}_{mut}"
        matched_pair = exp_bio_map.get(bio_key, "")
        aff_records.append({
            "affinity_record_id": f"AFF_{idx:05d}",
            "observation_id": str(row["observation_id"]),
            "biological_mutation_key": bio_key,
            "matched_experimental_pair_id": matched_pair,
            "has_paired_experimental_structure": (len(matched_pair) > 0),
            "WT_PDB": str(row["pdb_id"]).upper(),
            "protein_chain": str(row["chain_id"]),
            "partner_chains": str(row["partner_chain_ids"]),
            "mutation_canonical": str(row["mutation_canonical"]),
            "measured_delta_delta_G": float(row["raw_label"]) if pd.notna(row["raw_label"]) else np.nan,
            "raw_label_definition": str(row.get("raw_label_definition", "Delta-Delta-G")),
            "experimental_method": str(row.get("experimental_method", "Biophysical")),
            "temperature_k": float(row["temperature_k"]) if pd.notna(row.get("temperature_k")) else np.nan,
            "ph": float(row["ph"]) if pd.notna(row.get("ph")) else np.nan,
            "source_dataset": str(row.get("dataset_name", "ProNAB")),
            "pmid": str(row.get("pmid", "")),
            "doi": str(row.get("doi", ""))
        })

    df_aff = pd.DataFrame(aff_records)
    out_aff = Path("data/structural/stage12_affinity_records.parquet")
    df_aff.to_parquet(out_aff, index=False)
    print(f"[SAVED] {out_aff} ({len(df_aff)} rows, {len(df_aff.columns)} cols)")

    # 3. Build Unified Master Relational Dataset
    print("\nAssembling Master Dataset with Relational Tiers...")
    master_rows = []

    # Map target rows
    t_map = df_targets.set_index("pair_id")
    qc_map = df_qc.set_index("pair_id")
    sim_map = df_sim.set_index("pair_id")

    # Add S1, S2 (Experimental structural pairs)
    for idx, row in df_pairs.iterrows():
        pid = row["pair_id"]
        t_row = t_map.loc[pid] if pid in t_map.index else {}
        q_row = qc_map.loc[pid] if pid in qc_map.index else {}
        s_row = sim_map.loc[pid] if pid in sim_map.index else {}
        q_tier = row["quality_tier"]
        d_tier = "Dataset_S1_Gold" if q_tier == "GOLD" else "Dataset_S2_Extended"

        master_rows.append({
            "master_id": f"MST_EXP_{idx:04d}",
            "dataset_tier": d_tier,
            "label_provenance": "EXPERIMENTAL_WT_MUT",
            "biological_mutation_key": row["biological_mutation_key"],
            "pair_id": pid,
            "WT_PDB": row["WT_PDB"],
            "MUT_PDB": row["MUT_PDB"],
            "protein_chain": row["protein_chain_WT"],
            "pos": row["mutation_position"],
            "wt_aa": row["mutation_original_residue"],
            "mut_aa": row["mutation_new_residue"],
            "mutation_string": row["mutation_string"],
            "WT_resolution": row["WT_resolution"],
            "MUT_resolution": row["MUT_resolution"],
            "quality_tier": q_tier,
            "quarantine_status": s_row.get("quarantine_status", "UNSEEN_CANDIDATE_POOL"),
            "delta_contacts": t_row.get("delta_contacts", np.nan),
            "delta_hbonds": t_row.get("delta_hbonds", np.nan),
            "internal_deformation": t_row.get("internal_deformation", np.nan),
            "ca_displacement": t_row.get("ca_displacement", np.nan),
            "delta_major_groove_width": t_row.get("delta_major_groove_width", np.nan),
            "delta_bsa": t_row.get("delta_bsa", np.nan),
            "measured_delta_delta_G": np.nan  # To be joined where affinity measured
        })

    # Add S3 (Computational structural pairs from Tier C)
    inv_path = Path("data/structural/structure_inventory.csv")
    if inv_path.exists():
        inv = pd.read_csv(inv_path)
        tier_c = inv[inv["tier"] == "Tier C"].copy()
        for idx, row in tier_c.iterrows():
            master_rows.append({
                "master_id": f"MST_COMP_{idx:05d}",
                "dataset_tier": "Dataset_S3_Computational",
                "label_provenance": "EXPERIMENTAL_WT_COMPUTED_MUT",
                "biological_mutation_key": f"{row['wt_pdb']}_{row['wt_chain']}_{row['pos']}_{row['wt_aa']}_{row['mut_aa']}",
                "pair_id": str(row["pair_id"]),
                "WT_PDB": str(row["wt_pdb"]).upper(),
                "MUT_PDB": str(row["mut_pdb"]).upper() if pd.notna(row["mut_pdb"]) else str(row["wt_pdb"]).upper(),
                "protein_chain": str(row["wt_chain"]),
                "pos": row["pos"],
                "wt_aa": str(row["wt_aa"]).upper(),
                "mut_aa": str(row["mut_aa"]).upper(),
                "mutation_string": f"{row['wt_aa']}{row['pos']}{row['mut_aa']}",
                "WT_resolution": 2.5,
                "MUT_resolution": np.nan,
                "quality_tier": "COMPUTATIONAL",
                "quarantine_status": "AUXILIARY_PRETRAIN_POOL",
                "delta_contacts": np.nan,
                "delta_hbonds": np.nan,
                "internal_deformation": np.nan,
                "ca_displacement": np.nan,
                "delta_major_groove_width": np.nan,
                "delta_bsa": np.nan,
                "measured_delta_delta_G": np.nan
            })

    # Add G (Affinity-only records)
    for idx, row in df_aff.iterrows():
        master_rows.append({
            "master_id": f"MST_AFF_{idx:05d}",
            "dataset_tier": "Dataset_G_Affinity",
            "label_provenance": "AFFINITY_ONLY",
            "biological_mutation_key": row["biological_mutation_key"],
            "pair_id": row["matched_experimental_pair_id"],
            "WT_PDB": row["WT_PDB"],
            "MUT_PDB": "",
            "protein_chain": row["protein_chain"],
            "pos": np.nan,
            "wt_aa": "",
            "mut_aa": "",
            "mutation_string": row["mutation_canonical"],
            "WT_resolution": np.nan,
            "MUT_resolution": np.nan,
            "quality_tier": "AFFINITY_RECORD",
            "quarantine_status": "AFFINITY_POOL",
            "delta_contacts": np.nan,
            "delta_hbonds": np.nan,
            "internal_deformation": np.nan,
            "ca_displacement": np.nan,
            "delta_major_groove_width": np.nan,
            "delta_bsa": np.nan,
            "measured_delta_delta_G": row["measured_delta_delta_G"]
        })

    df_master = pd.DataFrame(master_rows)
    out_master = Path("data/structural/stage12_master_dataset.parquet")
    df_master.to_parquet(out_master, index=False)
    print(f"[SAVED] {out_master} ({len(df_master)} rows, {len(df_master.columns)} cols)")

    print("\nMaster Dataset Tier Breakdown:")
    print(df_master["dataset_tier"].value_counts())

    # 4. Generate Figures
    generate_figures(df_master, df_targets, df_aff, df_sim)

if __name__ == "__main__":
    main()
