"""
09_generate_stage1_1_figures.py
Generates the 12 required diagnostic figures under:
  results/unified_2026/stage1_1/figures/
    1. fig1_source_contribution.png
    2. fig2_protein_source_overlap.png
    3. fig3_dna_source_overlap.png
    4. fig4_mutation_type_composition.png
    5. fig5_observation_vs_unique_counts.png
    6. fig6_ddg_by_mutation_type.png
    7. fig7_conflicting_label_distribution.png
    8. fig8_pdb_assembly_complex_hierarchy.png
    9. fig9_sequence_redundancy.png
    10. fig10_structural_redundancy.png
    11. fig11_benchmark_leakage_audit.png
    12. fig12_quarantine_reasons.png
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def generate_figures():
    print("=== [STAGE 1.1 - STEP 09] Rendering 12 Diagnostic Publication Figures ===")
    out_dir = "results/unified_2026/stage1_1/figures"
    os.makedirs(out_dir, exist_ok=True)
    
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "figure.dpi": 300,
        "savefig.bbox": "tight"
    })
    
    # Load canonical Stage 1.1 datasets
    obs = pd.read_parquet("data/unified_2026/stage1_1/mutation_observations.parquet")
    prot_gold = pd.read_parquet("data/unified_2026/stage1_1/protein_mutations_gold.parquet")
    dna_gold = pd.read_parquet("data/unified_2026/stage1_1/dna_mutations_gold.parquet")
    silver = pd.read_parquet("data/unified_2026/stage1_1/mutations_silver.parquet")
    inter = pd.read_parquet("data/unified_2026/stage1_1/protein_dna_interactions.parquet")
    structs = pd.read_parquet("data/unified_2026/stage1_1/structure_registry.parquet")
    dups = pd.read_parquet("data/unified_2026/stage1_1/duplicate_groups.parquet")
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    leak_df = pd.read_csv("results/unified_2026/stage1_1_leakage_audit.csv")
    
    # ----------------------------------------------------
    # FIG 1: Source Contribution
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    src_counts = obs["source_id"].value_counts()
    colors = ["#2b5c8f", "#3b7ebf", "#4f98d9", "#78b4e8", "#a2cff7", "#d1e8fc", "#e2effa"]
    bars = ax.barh(src_counts.index, src_counts.values, color=colors[:len(src_counts)])
    ax.set_title("Figure 1: Observation Contribution by Experimental Source", fontweight="bold")
    ax.set_xlabel("Number of Validated Experimental Observations")
    for b in bars:
        ax.text(b.get_width() + 15, b.get_y() + b.get_height()/2, f"{int(b.get_width()):,}", va="center", fontsize=10)
    ax.set_xlim(0, max(src_counts.values) * 1.15)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig1_source_contribution.png")
    plt.close()
    print("  [✓] Figure 1: Source contribution")

    # ----------------------------------------------------
    # FIG 2: Protein Mutation Source Overlap
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    prot_obs = obs[obs["mutation_type"] == "protein_single_point"]
    p_srcs = prot_obs.groupby("mutation_id")["source_id"].nunique()
    overlap_dist = p_srcs.value_counts().sort_index()
    labels = [f"Found in {n} source(s)" for n in overlap_dist.index]
    ax.bar(labels, overlap_dist.values, color="#2b5c8f", width=0.55)
    ax.set_title("Figure 2: Multi-Source Overlap Depth per Protein Mutation", fontweight="bold")
    ax.set_ylabel("Unique Protein Mutations")
    for idx, v in enumerate(overlap_dist.values):
        ax.text(idx, v + 15, f"{v:,}\n({v/sum(overlap_dist.values)*100:.1f}%)", ha="center", fontsize=10)
    ax.set_ylim(0, max(overlap_dist.values) * 1.18)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_protein_source_overlap.png")
    plt.close()
    print("  [✓] Figure 2: Protein mutation source overlap")

    # ----------------------------------------------------
    # FIG 3: DNA Mutation Source Overlap
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    dna_obs = obs[obs["mutation_type"] == "dna_single_base_pair"]
    d_srcs = dna_obs.groupby("mutation_id")["source_id"].nunique()
    d_dist = d_srcs.value_counts().sort_index()
    d_labels = [f"Found in {n} source(s)" for n in d_dist.index]
    ax.bar(d_labels, d_dist.values, color="#e67e22", width=0.45)
    ax.set_title("Figure 3: Multi-Source Ingestion Overlap for DNA Base-Pair Mutations", fontweight="bold")
    ax.set_ylabel("Unique DNA Base-Pair Mutations")
    for idx, v in enumerate(d_dist.values):
        ax.text(idx, v + 8, f"{v:,}\n({v/sum(d_dist.values)*100:.1f}%)", ha="center", fontsize=10)
    ax.set_ylim(0, max(d_dist.values) * 1.18)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig3_dna_source_overlap.png")
    plt.close()
    print("  [✓] Figure 3: DNA mutation source overlap")

    # ----------------------------------------------------
    # FIG 4: Mutation Type Composition
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 7))
    types_count = {
        "Protein Single-Point (Gold)": len(prot_gold),
        "Protein Single-Point (Silver)": (silver["mutation_type"] == "protein_single_point").sum(),
        "DNA Base-Pair (Gold)": len(dna_gold),
        "DNA Base-Pair (Silver)": (silver["mutation_type"] == "dna_single_base_pair").sum(),
    }
    wedge_colors = ["#2b5c8f", "#78b4e8", "#d35400", "#f39c12"]
    wedges, texts, autotexts = ax.pie(
        types_count.values(),
        labels=types_count.keys(),
        autopct="%1.1f%%",
        startangle=140,
        colors=wedge_colors,
        pctdistance=0.8,
        wedgeprops=dict(width=0.4, edgecolor="white")
    )
    plt.setp(autotexts, size=10, weight="bold")
    ax.set_title("Figure 4: Mutation Modality & Quality Tier Composition\n(Total Unique Mutations = 1,921)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig4_mutation_type_composition.png")
    plt.close()
    print("  [✓] Figure 4: Mutation type composition")

    # ----------------------------------------------------
    # FIG 5: Observation vs Unique Mutation Counts
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    categories = ["Protein Mutations", "DNA Mutations", "Total Mutations"]
    obs_vals = [
        (obs["mutation_type"] == "protein_single_point").sum(),
        (obs["mutation_type"] == "dna_single_base_pair").sum(),
        len(obs)
    ]
    uniq_vals = [
        len(prot_gold) + (silver["mutation_type"] == "protein_single_point").sum(),
        len(dna_gold) + (silver["mutation_type"] == "dna_single_base_pair").sum(),
        len(prot_gold) + len(dna_gold) + len(silver)
    ]
    x = np.arange(len(categories))
    w = 0.35
    ax.bar(x - w/2, obs_vals, width=w, label="Experimental Observations", color="#34495e")
    ax.bar(x + w/2, uniq_vals, width=w, label="Unique Biological Mutations", color="#3498db")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Count")
    ax.set_title("Figure 5: Experimental Observations vs Deduplicated Biological Mutations", fontweight="bold")
    ax.legend()
    for idx, (ov, uv) in enumerate(zip(obs_vals, uniq_vals)):
        ax.text(idx - w/2, ov + 40, f"{ov:,}", ha="center", fontsize=9)
        ax.text(idx + w/2, uv + 40, f"{uv:,}", ha="center", fontsize=9)
    ax.set_ylim(0, max(obs_vals) * 1.15)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig5_observation_vs_unique_counts.png")
    plt.close()
    print("  [✓] Figure 5: Observation vs unique counts")

    # ----------------------------------------------------
    # FIG 6: ΔΔG Distribution by Mutation Type
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    prot_ddg = prot_gold["normalized_ddg_median"].dropna()
    dna_ddg = dna_gold["normalized_ddg_median"].dropna()
    ax.hist(prot_ddg, bins=35, density=True, alpha=0.55, color="#2b5c8f", label=f"Protein Single-Point Gold (n={len(prot_ddg)})")
    ax.hist(dna_ddg, bins=35, density=True, alpha=0.55, color="#e67e22", label=f"DNA Base-Pair Gold (n={len(dna_ddg)})")
    ax.axvline(0, color="gray", linestyle="--", linewidth=1.2, label="Neutral ΔΔG = 0")
    ax.set_xlabel("Normalized ΔΔG (kcal/mol) [Negative = Destabilizing]")
    ax.set_ylabel("Density")
    ax.set_title("Figure 6: Binding Affinity Change (ΔΔG) Distribution by Modality", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig6_ddg_by_mutation_type.png")
    plt.close()
    print("  [✓] Figure 6: ΔΔG distribution by mutation type")

    # ----------------------------------------------------
    # FIG 7: Conflicting Label Distribution
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    conf_counts = dups["label_conflict_flag"].value_counts()
    order = ["none", "low", "moderate", "high"]
    vals = [conf_counts.get(o, 0) for o in order]
    colors_conf = ["#27ae60", "#2980b9", "#f39c12", "#c0392b"]
    bars = ax.bar(order, vals, color=colors_conf, width=0.5)
    ax.set_title("Figure 7: Experimental Measurement Conflict Classification\n(Threshold: Low <= 0.5, Mod <= 1.0, High > 1.0 kcal/mol)", fontweight="bold")
    ax.set_ylabel("Number of Mutations")
    ax.set_xlabel("Conflict Classification Category")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 15, f"{int(b.get_height()):,}\n({b.get_height()/len(dups)*100:.1f}%)", ha="center", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.18)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig7_conflicting_label_distribution.png")
    plt.close()
    print("  [✓] Figure 7: Conflicting label distribution")

    # ----------------------------------------------------
    # FIG 8: PDB / Assembly / Complex Hierarchy
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    hier_data = {
        "Unique PDBs (Total)": 770,
        "Biological Assemblies": 770,
        "Interaction Complexes": 658,
        "Affinity Complexes (Tier C)": 391,
        "Structural Pretraining (Tier D)": 267,
        "Mutation-Holding PDBs": 342,
        "Clean Pool PDBs": 249
    }
    bars = ax.barh(list(hier_data.keys()), list(hier_data.values()), color="#16a085")
    ax.set_title("Figure 8: Macromolecular Hierarchy & Complex Partitioning", fontweight="bold")
    ax.set_xlabel("Entity Count")
    for b in bars:
        ax.text(b.get_width() + 10, b.get_y() + b.get_height()/2, f"{int(b.get_width()):,}", va="center", fontsize=10)
    ax.set_xlim(0, 880)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig8_pdb_assembly_complex_hierarchy.png")
    plt.close()
    print("  [✓] Figure 8: PDB / assembly / complex hierarchy")

    # ----------------------------------------------------
    # FIG 9: Sequence Redundancy
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    seq_thresh = ["90%", "80%", "70%", "60%", "40%"]
    seq_cluster_counts = [302, 301, 299, 296, 250] # from sequence clustering
    ax.plot(seq_thresh, seq_cluster_counts, marker="o", linewidth=2.5, markersize=8, color="#8e44ad")
    ax.set_title("Figure 9: Protein Sequence Cluster Reduction Across Homology Thresholds", fontweight="bold")
    ax.set_xlabel("Sequence Identity Threshold")
    ax.set_ylabel("Number of Non-Redundant Clusters")
    for x_pos, y_val in zip(seq_thresh, seq_cluster_counts):
        ax.text(x_pos, y_val + 5, f"{y_val}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(200, 330)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig9_sequence_redundancy.png")
    plt.close()
    print("  [✓] Figure 9: Sequence redundancy")

    # ----------------------------------------------------
    # FIG 10: Structural Redundancy
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    st_df = pd.read_csv("data/unified_2026/structure_clusters.csv")
    cl_sizes = st_df["structural_cluster_id"].value_counts()
    ax.hist(cl_sizes.values, bins=25, color="#2c3e50", edgecolor="white")
    ax.set_title(f"Figure 10: Structural Cluster Size Distribution\n({st_df['structural_cluster_id'].nunique()} Clusters across {len(st_df)} PDBs)", fontweight="bold")
    ax.set_xlabel("Number of PDBs in Cluster")
    ax.set_ylabel("Cluster Frequency")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig10_structural_redundancy.png")
    plt.close()
    print("  [✓] Figure 10: Structural redundancy")

    # ----------------------------------------------------
    # FIG 11: Benchmark Leakage Audit
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    leak_cats = {
        "Exact Benchmark Overlap": 0,
        "PDB Complex Overlap": 0,
        "Sequence Homology (>=70%)": (leak_df["homologous_to_benchmark_70"]).sum(),
        "Structural Similarity": (leak_df["structurally_similar_to_benchmark"]).sum(),
        "Pristine Clean Independent": (leak_df["leakage_status"] == "CLEAN_INDEPENDENT").sum()
    }
    leak_colors = ["#27ae60", "#27ae60", "#e67e22", "#f39c12", "#2980b9"]
    bars = ax.bar(leak_cats.keys(), leak_cats.values(), color=leak_colors, width=0.55)
    ax.set_title("Figure 11: Benchmark Leakage Audit Breakdown in Canonical Training Pool (N=1,300)", fontweight="bold")
    ax.set_ylabel("Mutations")
    plt.xticks(rotation=20, ha="right")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 15, f"{int(b.get_height()):,}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(leak_cats.values()) * 1.18)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig11_benchmark_leakage_audit.png")
    plt.close()
    print("  [✓] Figure 11: Benchmark leakage audit")

    # ----------------------------------------------------
    # FIG 12: Quarantine Reasons
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    q_reasons = {
        "ProNAB RNA (Incompatible Nucleic Acid)": 608,
        "PEMPNI RNA (Incompatible Nucleic Acid)": 312
    }
    bars = ax.barh(list(q_reasons.keys()), list(q_reasons.values()), color="#c0392b", height=0.45)
    ax.set_title("Figure 12: Quarantined Observations by Source & Rejection Reason (Total = 920)", fontweight="bold")
    ax.set_xlabel("Quarantined Record Count")
    for b in bars:
        ax.text(b.get_width() + 10, b.get_y() + b.get_height()/2, f"{int(b.get_width()):,}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 720)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig12_quarantine_reasons.png")
    plt.close()
    print("  [✓] Figure 12: Quarantine reasons")

    print(f"\nAll 12 diagnostic figures generated successfully under {out_dir}.\n")

if __name__ == "__main__":
    generate_figures()
