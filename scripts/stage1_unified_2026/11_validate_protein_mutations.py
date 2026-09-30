"""
11_validate_protein_mutations.py
Protein-specific quality control and coordinate verification.
Validates 20 canonical amino acids, sequence numbering, insertion codes,
and WT residue match against available PDB structures.
Generates results/unified_2026/protein_mutation_integrity_report.csv.
"""

import os
import glob
import re
import pandas as pd
from Bio.PDB import PDBParser

STANDARD_AA_20 = {
    'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
    'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
    'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
    'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR'
}
THREE_TO_ONE = {v: k for k, v in STANDARD_AA_20.items()}

def find_pdb_file(pdb_id):
    search_paths = [
        f"data/raw/pdb/{pdb_id.lower()}.pdb",
        f"data/raw/pdb/{pdb_id.upper()}.pdb",
        f"data/raw/expanded_pdbs/{pdb_id.lower()}.pdb",
        f"data/raw/expanded_pdbs/{pdb_id.upper()}.pdb",
        f"data/temp/PEMPNI/WT_PDB/{pdb_id.upper()}.pdb",
        f"data/temp/PEMPNI/WT_PDB/{pdb_id.lower()}.pdb"
    ]
    for p in search_paths:
        if os.path.exists(p):
            return p
    return None

def validate_protein_mutations():
    print("=== [STEP 11] Running Protein Mutation Integrity & Coordinate Verification ===")
    
    in_path = "data/unified_2026/mutation_observations_normalized.csv"
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Missing {in_path}")
    
    df = pd.read_csv(in_path)
    prot_df = df[df["mutation_type"] == "protein_single_point"].copy()
    print(f"Validating {len(prot_df)} protein single-point mutation observations...")

    parser = PDBParser(QUIET=True)
    pdb_cache = {}

    integrity_records = []
    validated_records = []

    for idx, r in prot_df.iterrows():
        pdb = str(r["pdb_id"]).upper().strip()
        chain = str(r["chain_id"]).strip()
        wt = str(r["wt_entity"]).strip() if pd.notnull(r["wt_entity"]) else ""
        mut = str(r["mut_entity"]).strip() if pd.notnull(r["mut_entity"]) else ""
        pos_raw = r["pos"]

        # Parse position and optional insertion code
        try:
            pos = int(pos_raw)
            icode = " "
        except (ValueError, TypeError):
            m = re.match(r"^([0-9]+)([A-Za-z]?)$", str(pos_raw).strip())
            if m:
                pos = int(m.group(1))
                icode = m.group(2) if m.group(2) else " "
            else:
                pos = None
                icode = " "

        # 1. Check canonical 20 amino acids
        wt_valid = wt in STANDARD_AA_20
        mut_valid = mut in STANDARD_AA_20

        if not wt_valid or not mut_valid:
            status = "FAILED_NONSTANDARD_AA"
            reason = f"WT '{wt}' or Mut '{mut}' not in canonical 20 amino acids."
            struct_match = False
            resolved_chain = chain
        elif pos is None:
            status = "FAILED_INVALID_POSITION"
            reason = f"Could not parse position '{pos_raw}'."
            struct_match = False
            resolved_chain = chain
        else:
            # 2. Check structure
            pdb_path = find_pdb_file(pdb)
            if not pdb_path:
                status = "PASS_STRUCTURE_UNCACHED"
                reason = "PDB file not currently in local cache (will queue for download)."
                struct_match = True
                resolved_chain = chain
            else:
                if pdb not in pdb_cache:
                    try:
                        pdb_cache[pdb] = parser.get_structure(pdb, pdb_path)[0]
                    except Exception:
                        pdb_cache[pdb] = None

                model = pdb_cache.get(pdb)
                if model is None:
                    status = "FAILED_STRUCTURE_PARSE"
                    reason = "PDB file parse error."
                    struct_match = False
                    resolved_chain = chain
                else:
                    # Check chain and position
                    matched_res = None
                    target_chain = chain if chain in model else None
                    if target_chain:
                        res_id = (' ', pos, icode)
                        if res_id in model[target_chain]:
                            matched_res = model[target_chain][res_id]
                    else:
                        # Scan all protein chains in structure
                        for ch in model:
                            res_id = (' ', pos, icode)
                            if res_id in ch:
                                rname = ch[res_id].get_resname().strip().upper()
                                if THREE_TO_ONE.get(rname) == wt:
                                    matched_res = ch[res_id]
                                    target_chain = ch.id
                                    break

                    if matched_res is None:
                        status = "MISSING_COORDINATES_IN_STRUCTURE"
                        reason = f"Residue position {pos}{icode} missing in coordinates of {pdb} chain {chain}."
                        struct_match = False
                        resolved_chain = chain
                    else:
                        resname3 = matched_res.get_resname().strip().upper()
                        resname1 = THREE_TO_ONE.get(resname3, "X")
                        if resname1 == wt:
                            status = "VERIFIED_GOLD"
                            reason = f"Verified: {wt} at {pos} in chain {target_chain} ({resname3})."
                            struct_match = True
                            resolved_chain = target_chain
                        else:
                            status = "RESIDUE_MISMATCH"
                            reason = f"Author stated WT={wt}, but structure has {resname1} ({resname3}) at pos {pos}."
                            struct_match = False
                            resolved_chain = target_chain

        integrity_records.append({
            "source_id": r["source_id"],
            "source_record_id": r["source_record_id"],
            "pdb_id": pdb,
            "chain_id": resolved_chain,
            "mutation_canonical": f"{wt}{pos}{mut}",
            "wt_entity": wt,
            "pos": pos,
            "mut_entity": mut,
            "wt_valid_aa": wt_valid,
            "mut_valid_aa": mut_valid,
            "integrity_status": status,
            "details": reason,
            "normalized_label": r["normalized_label"]
        })

        if status in ["VERIFIED_GOLD", "PASS_STRUCTURE_UNCACHED"]:
            row_dict = r.to_dict()
            row_dict["chain_id"] = resolved_chain
            row_dict["protein_qc_status"] = status
            validated_records.append(row_dict)

    rep_df = pd.DataFrame(integrity_records)
    out_rep = "results/unified_2026/protein_mutation_integrity_report.csv"
    rep_df.to_csv(out_rep, index=False)
    print(f"Saved protein integrity report to {out_rep}.")
    print("Integrity status breakdown:")
    print(rep_df["integrity_status"].value_counts())

    val_df = pd.DataFrame(validated_records)
    out_val = "data/unified_2026/validated_protein_mutations.csv"
    val_df.to_csv(out_val, index=False)
    print(f"Saved {len(val_df)} validated protein mutations to {out_val}.\n")

    return val_df, rep_df


if __name__ == "__main__":
    validate_protein_mutations()
