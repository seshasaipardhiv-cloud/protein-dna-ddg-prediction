"""
96_stage12_target_extraction.py
Stage 12 Target Extraction, Standardization & Provenance Tracking

Extracts and standardizes physical structural perturbation targets for verified structure pairs:
- Interface contact remodeling: Delta C = C_WT - C_MUT, contact-loss, contact-gain
- Hydrogen bond changes: Delta H = H_WT - H_MUT, H-bond loss, H-bond gain
- Local coordinate strain: neighbor_disp_mean (delta_int), local_rmsd, ca_displacement
- DNA major and minor groove perturbations: Delta w_major, Delta w_minor
- Solvent accessibility & buried surface area: Delta SASA, Delta BSA
- Tracks full provenance: WT/MUT sources, extraction scripts, coordinate preprocessing, atom selection

Outputs:
- data/structural/stage12_structural_targets.parquet
- reports/stage12_target_extraction_specification.md
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

def main():
    print("=" * 70)
    print("STAGE 12 - SCRIPT 96: STRUCTURAL TARGET EXTRACTION & STANDARDIZATION")
    print("=" * 70)

    # 1. Load Data
    bench_p = Path("data/structural/structural_experimental_benchmark.parquet")
    excl_p = Path("data/structural/structural_experimental_exclusions.parquet")
    verified_p = Path("data/structural/stage12_verified_structure_pairs.parquet")

    if not bench_p.exists() or not verified_p.exists():
        print("[ERROR] Required target source files missing!")
        return

    df_bench = pd.read_parquet(bench_p)
    df_excl = pd.read_parquet(excl_p) if excl_p.exists() else pd.DataFrame()
    df_verified = pd.read_parquet(verified_p).set_index("pair_id")

    raw_targets = pd.concat([df_bench, df_excl], ignore_index=True)
    print(f"Loaded {len(raw_targets)} raw structural target rows.")

    standardized_records = []

    for idx, row in raw_targets.iterrows():
        pair_id = str(row["pair_id"])
        v_info = df_verified.loc[pair_id] if pair_id in df_verified.index else {}

        wt_pdb = str(row["wt_pdb"]).upper()
        mut_pdb = str(row["mut_pdb"]).upper()
        wt_chain = str(row["wt_chain"])
        mut_chain = str(row["mut_chain"])
        pos = int(row["pos"]) if pd.notna(row["pos"]) else np.nan
        wt_aa = str(row["wt_aa"]).upper()
        mut_aa = str(row["mut_aa"]).upper()
        bio_event = str(row.get("bio_mutation_event", f"{wt_pdb}_{wt_chain}_{pos}_{wt_aa}_{mut_aa}"))
        q_tier = str(v_info.get("quality_tier", "SILVER"))

        # Physical targets
        delta_c = float(row.get("delta_contacts", np.nan))
        c_lost = int(row.get("contacts_lost", 0)) if pd.notna(row.get("contacts_lost")) else np.nan
        c_gained = int(row.get("contacts_gained", 0)) if pd.notna(row.get("contacts_gained")) else np.nan
        c_retained = int(row.get("contacts_retained", 0)) if pd.notna(row.get("contacts_retained")) else np.nan
        mut_c_lost = int(row.get("mut_site_contacts_lost", 0)) if pd.notna(row.get("mut_site_contacts_lost")) else np.nan
        mut_c_gained = int(row.get("mut_site_contacts_gained", 0)) if pd.notna(row.get("mut_site_contacts_gained")) else np.nan

        delta_h = float(row.get("delta_hbonds", np.nan))
        h_lost = int(row.get("hbonds_lost", 0)) if pd.notna(row.get("hbonds_lost")) else np.nan
        h_gained = int(row.get("hbonds_gained", 0)) if pd.notna(row.get("hbonds_gained")) else np.nan
        mut_delta_h = float(row.get("mut_site_delta_hbonds", np.nan))

        ca_disp = float(row.get("ca_displacement", np.nan))
        delta_int = float(row.get("neighbor_disp_mean", np.nan))
        loc_rmsd = float(row.get("local_rmsd", np.nan))
        bb_rmsd = float(row.get("global_bb_rmsd", np.nan))

        delta_major_groove = float(row.get("delta_major_groove_width", np.nan))
        delta_minor_groove = float(row.get("delta_minor_groove_width", np.nan))
        dna_valid = bool(row.get("dna_valid", True))

        delta_bsa = float(row.get("delta_bsa", np.nan))
        delta_sasa = float(row.get("delta_sasa_complex", np.nan))
        delta_min_dna = float(row.get("delta_min_dna_dist", np.nan))
        delta_ca_phos = float(row.get("delta_ca_phosphate_dist", np.nan))

        # Missing reasons
        missing_reasons = []
        if pd.isna(delta_major_groove):
            missing_reasons.append("dna_groove_unresolved_or_irregular")
        if pd.isna(ca_disp):
            missing_reasons.append("unresolved_ca_coordinate")
        missing_desc = "; ".join(missing_reasons) if missing_reasons else "NONE"

        standardized_records.append({
            "pair_id": pair_id,
            "biological_mutation_key": bio_event,
            "WT_PDB": wt_pdb,
            "MUT_PDB": mut_pdb,
            "protein_chain_WT": wt_chain,
            "protein_chain_MUT": mut_chain,
            "mutation_position": pos,
            "mutation_original_residue": wt_aa,
            "mutation_new_residue": mut_aa,
            "mutation_string": f"{wt_aa}{pos}{mut_aa}",
            "label_provenance": "EXPERIMENTAL_WT_MUT",
            "extraction_version": "Stage12_Canonical_V1",
            "extraction_script": "scripts/structural/96_stage12_target_extraction.py",
            "alignment_method": "Kabsch_Global_Backbone_CAlpha",
            "atom_selection_rule": "Heavy_Atoms_Cutoff_4.5A_Polar_Donor_Acceptor_3.5A",
            "quality_tier": q_tier,
            "delta_contacts": delta_c,
            "contacts_lost": c_lost,
            "contacts_gained": c_gained,
            "contacts_retained": c_retained,
            "mut_site_contacts_lost": mut_c_lost,
            "mut_site_contacts_gained": mut_c_gained,
            "delta_hbonds": delta_h,
            "hbonds_lost": h_lost,
            "hbonds_gained": h_gained,
            "mut_site_delta_hbonds": mut_delta_h,
            "ca_displacement": ca_disp,
            "internal_deformation": delta_int,
            "local_rmsd": loc_rmsd,
            "global_bb_rmsd": bb_rmsd,
            "delta_major_groove_width": delta_major_groove,
            "delta_minor_groove_width": delta_minor_groove,
            "dna_valid": dna_valid,
            "delta_bsa": delta_bsa,
            "delta_sasa_complex": delta_sasa,
            "delta_min_dna_dist": delta_min_dna,
            "delta_ca_phosphate_dist": delta_ca_phos,
            "missing_target_reason": missing_desc
        })

    df_targets = pd.DataFrame(standardized_records)

    # Save to Parquet
    out_parquet = Path("data/structural/stage12_structural_targets.parquet")
    df_targets.to_parquet(out_parquet, index=False)
    print(f"\n[SAVED] {out_parquet} ({len(df_targets)} rows, {len(df_targets.columns)} cols)")

    # Print summary statistics
    print("\nTarget Summary Statistics (Mean +- Std):")
    for col in ["delta_contacts", "delta_hbonds", "internal_deformation", "ca_displacement", "delta_major_groove_width", "delta_bsa"]:
        vals = df_targets[col].dropna()
        print(f"  {col:<26}: Mean = {vals.mean():>7.2f}, Std = {vals.std():>6.2f}, N = {len(vals):>3}")

    # Generate Specification Document
    out_spec = Path("reports/stage12_target_extraction_specification.md")
    with open(out_spec, "w", encoding="utf-8") as f:
        f.write("# Stage 12: Target Extraction & Mathematical Specification\n\n")
        f.write("## 1. Operational Definitions & Equations\n\n")

        f.write("### 1.1 Interface Contact Remodeling ($\\Delta\\text{Contacts}$)\n")
        f.write("Intermolecular heavy-atom distance threshold: $d_{\\text{thresh}} = 4.50\\text{ \\AA}$.\n\n")
        f.write("$$\\Delta C = C_{\\text{WT}} - C_{\\text{MUT}}$$\n\n")
        f.write("- **Contact Loss:** Pairs where $d_{\\text{WT}} \\le 4.5\\text{ \\AA}$ and $d_{\\text{MUT}} > 4.5\\text{ \\AA}$.\n")
        f.write("- **Contact Gain:** Pairs where $d_{\\text{WT}} > 4.5\\text{ \\AA}$ and $d_{\\text{MUT}} \\le 4.5\\text{ \\AA}$.\n\n")

        f.write("### 1.2 Hydrogen-Bond Perturbation ($\\Delta\\text{HBonds}$)\n")
        f.write("Geometric criteria: Donor-acceptor distance $d_{DA} \\le 3.50\\text{ \\AA}$, angle $\\theta_{D-H\\cdots A} \\ge 120^\\circ$.\n\n")
        f.write("$$\\Delta H = H_{\\text{WT}} - H_{\\text{MUT}}$$\n\n")

        f.write("### 1.3 Local Neighbor-Relative Internal Deformation ($\\delta_{\\text{int}}$)\n")
        f.write("Calculated across the $K = 5$ nearest spatial $\\text{C}\\alpha$ neighbors in the wild-type crystal structure:\n\n")
        f.write("$$\\delta_{\\text{int}} = \\frac{1}{K} \\sum_{k=1}^K \\left| \\|\\mathbf{r}_{\\text{mut}} - \\mathbf{r}_k\\|_{\\text{MUT}} - \\|\\mathbf{r}_{\\text{wt}} - \\mathbf{r}_k\\|_{\\text{WT}} \\right|$$\n\n")
        f.write("This quantity is strictly invariant to whole-complex rigid-body rotation and hinge-lever motions.\n\n")

        f.write("### 1.4 DNA Major & Minor Groove Remodeling ($\\Delta w_{\\text{groove}}$)\n")
        f.write("Measured as phosphorus-to-phosphorus distances across the groove floor minus the idealized canonical B-DNA width:\n\n")
        f.write("$$\\Delta w_{\\text{major}} = w_{\\text{major}}^{\\text{MUT}} - w_{\\text{major}}^{\\text{WT}}$$\n\n")
        f.write("If DNA strands possess missing phosphate atoms or irregular non-duplex geometries, the target stores `NaN` with the explicit flag `dna_groove_unresolved_or_irregular`.\n\n")

        f.write("### 1.5 Buried Surface Area ($\\Delta\\text{BSA}$)\n")
        f.write("Calculated via Shrake-Rupley solvent accessibility rolling-probe algorithm (probe radius $1.4\\text{ \\AA}$):\n\n")
        f.write("$$\\text{BSA} = \\text{SASA}_{\\text{protein}} + \\text{SASA}_{\\text{DNA}} - \\text{SASA}_{\\text{complex}}$$\n")
        f.write("$$\\Delta\\text{BSA} = \\text{BSA}_{\\text{WT}} - \\text{BSA}_{\\text{MUT}}$$\n\n")

        f.write("## 2. Provenance & Standardization Audit\n")
        f.write("- **Extraction Pipeline:** `scripts/structural/96_stage12_target_extraction.py`\n")
        f.write("- **Standardization Engine:** `Stage12_Canonical_V1`\n")
        f.write("- **Supervision Class:** `EXPERIMENTAL_WT_MUT`\n")
        f.write(f"- **Total Target Profiles Extracted:** {len(df_targets)}\n")

    print(f"[SAVED] {out_spec}")

if __name__ == "__main__":
    main()
