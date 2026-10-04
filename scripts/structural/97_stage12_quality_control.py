"""
97_stage12_quality_control.py
Stage 12 Transparent Quality Scoring & Biological Event Deduplication

1. Implements a multi-component quality score (0 to 100):
   - Resolution score (0-30 pts)
   - Backbone RMSD alignment score (0-25 pts)
   - DNA duplex integrity score (0-20 pts)
   - Mutation-site coordinate resolution score (0-15 pts)
   - Experimental provenance score (0-10 pts)
2. Distinguishes biological mutation events from independent structural observations.
3. Audits observation counts per biological mutation.

Outputs:
- data/structural/stage12_quality_control.parquet
- reports/stage12_quality_control.md
- reports/stage12_structural_quality_schema.md
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

def compute_quality_score(row):
    """Calculates transparent 5-component quality score."""
    # 1. Resolution score (0-30)
    wt_res = row.get("WT_resolution", 2.8)
    mut_res = row.get("MUT_resolution", 2.8)
    max_res = max(wt_res if pd.notna(wt_res) else 2.8, mut_res if pd.notna(mut_res) else 2.8)
    
    if max_res <= 2.0:
        s_res = 30.0
    elif max_res <= 2.5:
        s_res = 25.0
    elif max_res <= 3.0:
        s_res = 15.0
    else:
        s_res = 5.0

    # 2. Backbone RMSD score (0-25)
    rmsd = row.get("global_bb_rmsd", np.nan)
    if pd.isna(rmsd) or rmsd > 4.0:
        s_rmsd = 0.0
    elif rmsd <= 0.5:
        s_rmsd = 25.0
    elif rmsd <= 1.0:
        s_rmsd = 20.0
    elif rmsd <= 1.5:
        s_rmsd = 15.0
    elif rmsd <= 2.5:
        s_rmsd = 10.0
    else:
        s_rmsd = 5.0

    # 3. DNA integrity score (0-20)
    dna_val = bool(row.get("dna_valid", True))
    s_dna = 20.0 if dna_val else 10.0

    # 4. Mutation site coordinate resolution (0-15)
    ca_disp = row.get("ca_displacement", np.nan)
    if pd.isna(ca_disp):
        s_mut = 0.0
    elif ca_disp <= 0.8:
        s_mut = 15.0
    elif ca_disp <= 1.5:
        s_mut = 10.0
    else:
        s_mut = 5.0

    # 5. Experimental method & provenance (0-10)
    wt_method = str(row.get("WT_experimental_method", "x-ray")).lower()
    s_prov = 10.0 if ("x-ray" in wt_method or "cryo" in wt_method) else 6.0

    total_score = s_res + s_rmsd + s_dna + s_mut + s_prov
    return s_res, s_rmsd, s_dna, s_mut, s_prov, total_score

def main():
    print("=" * 70)
    print("STAGE 12 - SCRIPT 97: TRANSPARENT QUALITY CONTROL & BIOLOGICAL DEDUPLICATION")
    print("=" * 70)

    # 1. Load Verified Pairs
    verified_p = Path("data/structural/stage12_verified_structure_pairs.parquet")
    if not verified_p.exists():
        print(f"[ERROR] {verified_p} not found!")
        return

    df_pairs = pd.read_parquet(verified_p)
    print(f"Loaded {len(df_pairs)} verified structure pairs.")

    qc_records = []
    for idx, row in df_pairs.iterrows():
        s_res, s_rmsd, s_dna, s_mut, s_prov, total_score = compute_quality_score(row)
        
        # Tier assignment from score
        if row["quality_tier"] == "REJECTED" or total_score < 35.0:
            tier = "REJECTED"
        elif total_score >= 80.0 and row.get("dna_valid", True):
            tier = "GOLD"
        elif total_score >= 60.0:
            tier = "SILVER"
        else:
            tier = "BRONZE"

        qc_records.append({
            "pair_id": row["pair_id"],
            "biological_mutation_key": row["biological_mutation_key"],
            "WT_PDB": row["WT_PDB"],
            "MUT_PDB": row["MUT_PDB"],
            "score_resolution": s_res,
            "score_backbone_rmsd": s_rmsd,
            "score_dna_integrity": s_dna,
            "score_mutation_site": s_mut,
            "score_provenance": s_prov,
            "composite_quality_score": total_score,
            "quality_tier": tier,
            "is_rejected": (tier == "REJECTED")
        })

    df_qc = pd.DataFrame(qc_records)

    # 2. Biological Mutation Event Analysis
    bio_events = df_qc.groupby("biological_mutation_key").agg(
        observation_count=("pair_id", "count"),
        best_quality_tier=("quality_tier", lambda x: "GOLD" if "GOLD" in list(x) else "SILVER" if "SILVER" in list(x) else "BRONZE"),
        max_composite_score=("composite_quality_score", "max"),
        pdb_list=("WT_PDB", lambda x: ",".join(sorted(set(x))))
    ).reset_index()

    print(f"\nUnique Biological Mutation Events: {len(bio_events)}")
    print(f"Total Structural Observations: {len(df_qc)}")
    print(f"Multi-Observation Biological Events (>=2 structures): {(bio_events['observation_count'] >= 2).sum()}")

    # Add observation count to pair records
    obs_map = bio_events.set_index("biological_mutation_key")["observation_count"].to_dict()
    df_qc["observation_count_for_event"] = df_qc["biological_mutation_key"].map(obs_map)

    # Save to Parquet
    out_parquet = Path("data/structural/stage12_quality_control.parquet")
    df_qc.to_parquet(out_parquet, index=False)
    print(f"\n[SAVED] {out_parquet} ({len(df_qc)} rows, {len(df_qc.columns)} cols)")

    # 3. Generate Schema Report
    out_schema = Path("reports/stage12_structural_quality_schema.md")
    with open(out_schema, "w", encoding="utf-8") as f:
        f.write("# Stage 12: Structural Quality Scoring Schema\n\n")
        f.write("## 1. Transparent 5-Component Quality Score Formula\n\n")
        f.write("$$S_{\\text{QC}} = S_{\\text{res}} + S_{\\text{rmsd}} + S_{\\text{dna}} + S_{\\text{mut}} + S_{\\text{prov}} \\in [0, 100]$$\n\n")
        
        f.write("### Component Definitions\n")
        f.write("1. **Resolution Score ($S_{\\text{res}} \\in [0, 30]$):**\n")
        f.write("   - $\\le 2.0\\text{ \\AA}$: 30 pts\n")
        f.write("   - $2.0 - 2.5\\text{ \\AA}$: 25 pts\n")
        f.write("   - $2.5 - 3.0\\text{ \\AA}$: 15 pts\n")
        f.write("   - $> 3.0\\text{ \\AA}$ or NMR: 5 pts\n\n")

        f.write("2. **Backbone RMSD Alignment Score ($S_{\\text{rmsd}} \\in [0, 25]$):**\n")
        f.write("   - $\\text{RMSD} \\le 0.5\\text{ \\AA}$: 25 pts\n")
        f.write("   - $\\text{RMSD} \\le 1.0\\text{ \\AA}$: 20 pts\n")
        f.write("   - $\\text{RMSD} \\le 1.5\\text{ \\AA}$: 15 pts\n")
        f.write("   - $\\text{RMSD} \\le 2.5\\text{ \\AA}$: 10 pts\n")
        f.write("   - $\\text{RMSD} > 2.5\\text{ \\AA}$: 5 pts (0 pts if $> 4.0\\text{ \\AA}$)\n\n")

        f.write("3. **DNA Duplex Integrity ($S_{\\text{dna}} \\in [0, 20]$):**\n")
        f.write("   - Valid, intact duplex: 20 pts\n")
        f.write("   - Partial groove irregularity: 10 pts\n\n")

        f.write("4. **Mutation-Site Resolution ($S_{\\text{mut}} \\in [0, 15]$):**\n")
        f.write("   - Resolved with minimal displacement $\\le 0.8\\text{ \\AA}$: 15 pts\n")
        f.write("   - Resolved with displacement $\\le 1.5\\text{ \\AA}$: 10 pts\n")
        f.write("   - Unresolved Ca: 0 pts\n\n")

        f.write("5. **Experimental Provenance ($S_{\\text{prov}} \\in [0, 10]$):**\n")
        f.write("   - High-resolution X-ray or Cryo-EM: 10 pts\n")
        f.write("   - Solution NMR: 6 pts\n\n")

        f.write("### Quality Tier Thresholds\n")
        f.write("- **GOLD:** $S_{\\text{QC}} \\ge 80.0$ and fully intact DNA\n")
        f.write("- **SILVER:** $60.0 \\le S_{\\text{QC}} < 80.0$\n")
        f.write("- **BRONZE:** $35.0 \\le S_{\\text{QC}} < 60.0$\n")
        f.write("- **REJECTED:** $S_{\\text{QC}} < 35.0$ or severe structural failure\n")

    print(f"[SAVED] {out_schema}")

    # 4. Generate QC & Deduplication Report
    out_qc = Path("reports/stage12_quality_control.md")
    tier_counts = df_qc["quality_tier"].value_counts()
    with open(out_qc, "w", encoding="utf-8") as f:
        f.write("# Stage 12: Quality Control & Deduplication Report\n\n")
        f.write("## 1. Quality Tier Distribution\n")
        f.write("| Quality Tier | Structural Observation Count | Percentage |\n")
        f.write("| :--- | :---: | :---: |\n")
        for t, c in tier_counts.items():
            f.write(f"| {t} | {c} | {c/len(df_qc)*100:.1f}% |\n")

        f.write("\n## 2. Biological Mutation Events vs Independent Observations\n")
        f.write(f"- Total Independent Structural Observations: **{len(df_qc)}**\n")
        f.write(f"- Total Unique Biological Mutation Events: **{len(bio_events)}**\n")
        f.write(f"- Events with Multiple Crystallographic Determinations: **{(bio_events['observation_count'] >= 2).sum()}**\n\n")

        f.write("### Top Biological Mutation Events with Multiple Independent Structures\n")
        f.write("| Biological Mutation Key | Observation Count | Best Quality Tier | Max QC Score |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")
        for _, r in bio_events.sort_values(by="observation_count", ascending=False).head(10).iterrows():
            f.write(f"| `{r['biological_mutation_key']}` | {r['observation_count']} | {r['best_quality_tier']} | {r['max_composite_score']:.1f} |\n")

    print(f"[SAVED] {out_qc}")

if __name__ == "__main__":
    main()
