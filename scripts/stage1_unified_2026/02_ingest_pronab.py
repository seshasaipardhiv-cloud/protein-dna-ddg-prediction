"""
02_ingest_pronab.py
Ingest ProNAB single-point mutations from raw CSV/HTML.
Strictly filter for DNA (dsDNA, ssDNA).
Quarantine RNA records with reason 'RNA_NUCLEIC_ACID_TYPE'.
"""

import os
import re
import pandas as pd

def ingest_pronab():
    print("=== [STEP 02] Ingesting ProNAB Data with Strict DNA Filtering ===")
    raw_path = "data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv"
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Missing ProNAB raw file: {raw_path}")
    
    raw_df = pd.read_csv(raw_path)
    print(f"Loaded {len(raw_df)} total records from {raw_path}")
    print("NA-TYPE distribution:")
    print(raw_df["NA-TYPE"].value_counts())

    # Strictly separate DNA vs RNA vs ambiguous
    dna_mask = raw_df["NA-TYPE"].str.contains("DNA", na=False, case=False)
    rna_mask = raw_df["NA-TYPE"].str.contains("RNA", na=False, case=False)

    dna_df = raw_df[dna_mask].copy()
    quarantine_df = raw_df[~dna_mask].copy()
    
    quarantine_records = []
    for idx, r in quarantine_df.iterrows():
        quarantine_records.append({
            "source_id": "PRONAB_RAW",
            "source_record_id": f"PRONAB_ROW_{idx}",
            "pdb_id": str(r.get("PDB", "")).upper().strip(),
            "raw_mutation": str(r.get("MUTATION", "")).strip(),
            "raw_na_type": str(r.get("NA-TYPE", "")).strip(),
            "quarantine_reason": "RNA_NUCLEIC_ACID_TYPE" if "RNA" in str(r.get("NA-TYPE", "")).upper() else "NON_DNA_NUCLEIC_ACID",
            "details": f"Excluded from protein-DNA dataset. Resolution={r.get('Resolution')}, Uniprot={r.get('Uniprot')}"
        })
    
    # Save quarantine
    q_df = pd.DataFrame(quarantine_records)
    out_q = "data/unified_2026/quarantine_pronab.csv"
    q_df.to_csv(out_q, index=False)
    print(f"Quarantined {len(q_df)} RNA/non-DNA records to {out_q}")

    # Standardize DNA records
    # MUTATION column format: e.g. "F K148A" or "A L116A" -> Chain WT_Res Pos Mut_Res
    parsed_records = []
    for idx, r in dna_df.iterrows():
        pdb = str(r["PDB"]).upper().strip()
        mut_str = str(r["MUTATION"]).strip()
        ddg = float(r["DDG"])
        na_type = str(r["NA-TYPE"]).strip()
        resolution = r.get("Resolution", None)
        uniprot = r.get("Uniprot", None)

        # Parse "Chain WT_Pos_Mut"
        # Match chain and mutation e.g. 'F K148A'
        parts = mut_str.split()
        if len(parts) == 2:
            chain = parts[0].strip()
            mutation = parts[1].strip()
        else:
            # Fallback regex
            m = re.match(r"^([A-Za-z0-9])\s*([A-Za-z]+)([0-9]+)([A-Za-z]+)$", mut_str)
            if m:
                chain = m.group(1)
                mutation = m.group(2) + m.group(3) + m.group(4)
            else:
                chain = "A"
                mutation = mut_str

        # Parse mutation details
        m_detail = re.match(r"^([A-Z])([0-9]+)([A-Z])$", mutation)
        if m_detail:
            wt = m_detail.group(1)
            pos = int(m_detail.group(2))
            mut = m_detail.group(3)
            mut_type = "protein_single_point"
        else:
            wt, pos, mut = None, None, None
            mut_type = "ambiguous"

        parsed_records.append({
            "source_id": "PRONAB_DNA",
            "source_record_id": f"PRONAB_DNA_{idx:04d}",
            "dataset_name": "ProNAB_mmCSM_NA_DNA",
            "pdb_id": pdb,
            "chain_id": chain,
            "partner_chain_ids": "DNA",
            "mutation_raw": mut_str,
            "mutation_canonical": f"{wt}{pos}{mut}" if wt else mutation,
            "mutation_type": mut_type,
            "wt_entity": wt,
            "pos": pos,
            "mut_entity": mut,
            "raw_label": ddg,
            "raw_label_unit": "kcal/mol",
            "raw_label_definition": "ΔΔG",
            "source_sign_convention": "project_standard",  # ProNAB reports negative for destabilizing
            "temperature_k": 298.15,
            "ph": 7.0,
            "ionic_strength_m": None,
            "experimental_method": "X-ray / Fluorescence / Literature",
            "pmid": None,
            "doi": "10.1093/nar/gkab973",
            "na_type": na_type,
            "resolution": resolution,
            "uniprot": uniprot
        })

    ingested_df = pd.DataFrame(parsed_records)
    out_path = "data/unified_2026/ingested_pronab_dna.csv"
    ingested_df.to_csv(out_path, index=False)
    print(f"Successfully ingested {len(ingested_df)} DNA records to {out_path} across {ingested_df['pdb_id'].nunique()} PDBs.\n")
    return ingested_df


if __name__ == "__main__":
    ingest_pronab()
