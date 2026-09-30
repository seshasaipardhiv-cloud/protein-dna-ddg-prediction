"""
03_ingest_sampdi.py
Ingest SAMPDI-3Dv2 protein mutation (S596, including S419)
and DNA mutation (D502, including D463) datasets from Excel archive.
Preserves version provenance and separates protein vs DNA branches.
"""

import os
import pandas as pd

def ingest_sampdi():
    print("=== [STEP 03] Ingesting SAMPDI-3Dv2 Protein (S596) & DNA (D502) Data ===")
    excel_path = "data/temp/SAMPDI/Dataset/Datasets_S596_and_D502.xlsx"
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Missing SAMPDI excel file: {excel_path}")
    
    xl = pd.ExcelFile(excel_path)
    
    # 1. Ingest S596 (Protein Mutations)
    s596_raw = xl.parse("S596")
    print(f"Loaded {len(s596_raw)} rows from Sheet S596")
    
    protein_records = []
    for idx, r in s596_raw.iterrows():
        pdb = str(r["PDB"]).upper().strip()
        chain = str(r["Protein_chain"]).strip()
        dna_chains = str(r.get("DNA_chains", "")).strip()
        wt = str(r["Wild"]).strip()
        pos = int(r["Position"])
        mut = str(r["Mutant"]).strip()
        ddg = float(r["Experimental_ΔΔG_kcal_per_mol"])
        ver = int(r["Version"])
        pmid = str(r.get("Source_PMID", ""))

        dataset_tag = "SAMPDI_S419" if ver == 1 else "SAMPDI_S596_EXPANSION"

        protein_records.append({
            "source_id": "SAMPDI_3Dv2_PROTEIN",
            "source_record_id": str(r["Identifier"]),
            "dataset_name": dataset_tag,
            "pdb_id": pdb,
            "chain_id": chain,
            "partner_chain_ids": dna_chains,
            "mutation_raw": f"{wt}{pos}{mut}",
            "mutation_canonical": f"{wt}{pos}{mut}",
            "mutation_type": "protein_single_point",
            "wt_entity": wt,
            "pos": pos,
            "mut_entity": mut,
            "raw_label": ddg,
            "raw_label_unit": "kcal/mol",
            "raw_label_definition": "ΔΔG",
            "source_sign_convention": "project_standard", # Negative = destabilizing
            "temperature_k": 298.15,
            "ph": 7.0,
            "ionic_strength_m": None,
            "experimental_method": "Literature / PremPDI",
            "pmid": pmid,
            "doi": "10.1093/bioinformatics/btab567",
            "version": ver
        })
    
    s596_df = pd.DataFrame(protein_records)
    out_s596 = "data/unified_2026/ingested_sampdi_protein_s596.csv"
    s596_df.to_csv(out_s596, index=False)
    print(f"Saved {len(s596_df)} protein mutations to {out_s596} (S419: {(s596_df['version']==1).sum()}, v2: {(s596_df['version']==2).sum()})")

    # 2. Ingest D502 (DNA Mutations)
    d502_raw = xl.parse("D502")
    print(f"Loaded {len(d502_raw)} rows from Sheet D502")
    
    dna_records = []
    for idx, r in d502_raw.iterrows():
        pdb = str(r["PDB"]).upper().strip()
        prot_chain = str(r.get("Protein_chain", "")).strip()
        dna_chain = str(r.get("DNA_chains", "")).strip()
        wt = str(r["Wild"]).strip().upper()
        pos = int(r["Position"])
        mut = str(r["Mutant"]).strip().upper()
        ddg = float(r["Experimental_ΔΔG_kcal_per_mol"])
        ver = int(r["Version"])
        pmid = str(r.get("PMID", ""))

        dataset_tag = "SAMPDI_D463" if ver == 1 else "SAMPDI_D502_EXPANSION"
        mut_type = "dna_single_base_pair" if len(wt) == 2 and len(mut) == 2 else "dna_single_base"

        # Determine primary mutated DNA chain if multiple specified
        primary_dna_chain = dna_chain[0] if len(dna_chain) > 0 else "B"

        dna_records.append({
            "source_id": "SAMPDI_3Dv2_DNA",
            "source_record_id": str(r["Identifier"]),
            "dataset_name": dataset_tag,
            "pdb_id": pdb,
            "chain_id": primary_dna_chain,
            "partner_chain_ids": prot_chain,
            "mutation_raw": f"{wt}{pos}{mut}",
            "mutation_canonical": f"{wt}{pos}{mut}",
            "mutation_type": mut_type,
            "wt_entity": wt,
            "pos": pos,
            "mut_entity": mut,
            "raw_label": ddg,
            "raw_label_unit": "kcal/mol",
            "raw_label_definition": "ΔΔG",
            "source_sign_convention": "project_standard",
            "temperature_k": 298.15,
            "ph": 7.0,
            "ionic_strength_m": None,
            "experimental_method": "Literature / Surface Plasmon Resonance / EMSA",
            "pmid": pmid,
            "doi": "10.1093/bioinformatics/btab567",
            "version": ver
        })
    
    d502_df = pd.DataFrame(dna_records)
    out_d502 = "data/unified_2026/ingested_sampdi_dna_d502.csv"
    d502_df.to_csv(out_d502, index=False)
    print(f"Saved {len(d502_df)} DNA mutations to {out_d502} (D463/D460: {(d502_df['version']==1).sum()}, v2: {(d502_df['version']==2).sum()}) across {d502_df['pdb_id'].nunique()} PDBs.\n")

    return s596_df, d502_df


if __name__ == "__main__":
    ingest_sampdi()
