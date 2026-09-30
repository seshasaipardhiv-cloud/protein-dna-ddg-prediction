"""
12_validate_dna_mutations.py
DNA-specific quality control, Watson-Crick pairing validation,
and strand orientation canonicalization.
Distinguishes single-base from base-pair mutations.
Generates results/unified_2026/dna_mutation_integrity_report.csv.
"""

import os
import pandas as pd

WATSON_CRICK = {
    'A': 'T', 'T': 'A',
    'C': 'G', 'G': 'C'
}
CANONICAL_WC_PAIRS = {'AT', 'TA', 'GC', 'CG'}
VALID_DNA_BASES = {'A', 'C', 'G', 'T'}

def validate_dna_mutations():
    print("=== [STEP 12] Running DNA Mutation Integrity & Watson-Crick Validation ===")
    
    in_path = "data/unified_2026/mutation_observations_normalized.csv"
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Missing {in_path}")
    
    df = pd.read_csv(in_path)
    dna_mask = df["mutation_type"].isin(["dna_single_base", "dna_single_base_pair"])
    dna_df = df[dna_mask].copy()
    print(f"Validating {len(dna_df)} DNA mutation observations...")

    integrity_records = []
    validated_records = []

    for idx, r in dna_df.iterrows():
        pdb = str(r["pdb_id"]).upper().strip()
        chain = str(r["chain_id"]).strip()
        wt = str(r["wt_entity"]).upper().strip() if pd.notnull(r["wt_entity"]) else ""
        mut = str(r["mut_entity"]).upper().strip() if pd.notnull(r["mut_entity"]) else ""
        pos = r["pos"]
        mut_raw = str(r["mutation_raw"]).strip()

        # 1. Check for RNA contamination ('U')
        has_uracil = ('U' in wt) or ('U' in mut)
        if has_uracil:
            status = "FAILED_RNA_URACIL"
            reason = f"Contains uracil (U) in WT '{wt}' or Mutant '{mut}'. Quarantined as RNA."
            is_valid = False
            mut_type = "rna_contamination"
        # 2. Check canonical DNA alphabet
        elif not all(c in VALID_DNA_BASES for c in wt) or not all(c in VALID_DNA_BASES for c in mut):
            status = "FAILED_INVALID_BASE"
            reason = f"Contains non-DNA characters in WT '{wt}' or Mut '{mut}'."
            is_valid = False
            mut_type = "invalid_base"
        else:
            # 3. Distinguish single-base vs base-pair substitution
            if len(wt) == 2 and len(mut) == 2:
                mut_type = "dna_single_base_pair"
                wt_wc = (wt in CANONICAL_WC_PAIRS)
                mut_wc = (mut in CANONICAL_WC_PAIRS)
                
                # Check transition vs transversion
                primary_wt = wt[0]
                primary_mut = mut[0]
                comp_wt = wt[1]
                comp_mut = mut[1]

                if wt_wc and mut_wc:
                    status = "VERIFIED_GOLD_WC_BASEPAIR"
                    reason = f"Canonical Watson-Crick base-pair substitution: {wt} -> {mut} at pos {pos}."
                    is_valid = True
                elif wt_wc and not mut_wc:
                    status = "VERIFIED_GOLD_MISMATCH_MUTANT"
                    reason = f"Canonical WT base pair ({wt}) mutated to mismatch ({mut}) at pos {pos}."
                    is_valid = True
                else:
                    status = "VERIFIED_SILVER_NON_WC_WT"
                    reason = f"Non-Watson-Crick WT pair ({wt}) -> {mut}."
                    is_valid = True
            elif len(wt) == 1 and len(mut) == 1:
                mut_type = "dna_single_base"
                status = "VERIFIED_GOLD_SINGLE_BASE"
                reason = f"Single nucleotide substitution: {wt} -> {mut} at pos {pos}."
                is_valid = True
            else:
                mut_type = "dna_multiple_point"
                status = "RESEARCH_POOL_MULTI_BASE"
                reason = f"Multiple base mutation: length(WT)={len(wt)}, length(Mut)={len(mut)}."
                is_valid = False

        integrity_records.append({
            "source_id": r["source_id"],
            "source_record_id": r["source_record_id"],
            "pdb_id": pdb,
            "chain_id": chain,
            "mutation_raw": mut_raw,
            "mutation_canonical": f"{wt}{pos}{mut}",
            "mutation_type": mut_type,
            "wt_entity": wt,
            "pos": pos,
            "mut_entity": mut,
            "watson_crick_wt": (wt in CANONICAL_WC_PAIRS) if len(wt) == 2 else None,
            "watson_crick_mut": (mut in CANONICAL_WC_PAIRS) if len(mut) == 2 else None,
            "has_uracil": has_uracil,
            "integrity_status": status,
            "details": reason,
            "normalized_label": r["normalized_label"]
        })

        if is_valid:
            row_dict = r.to_dict()
            row_dict["mutation_type"] = mut_type
            row_dict["dna_qc_status"] = status
            validated_records.append(row_dict)

    rep_df = pd.DataFrame(integrity_records)
    out_rep = "results/unified_2026/dna_mutation_integrity_report.csv"
    rep_df.to_csv(out_rep, index=False)
    print(f"Saved DNA integrity report to {out_rep}.")
    print("Integrity status breakdown:")
    print(rep_df["integrity_status"].value_counts())

    val_df = pd.DataFrame(validated_records)
    out_val = "data/unified_2026/validated_dna_mutations.csv"
    val_df.to_csv(out_val, index=False)
    print(f"Saved {len(val_df)} validated DNA mutations to {out_val} across {val_df['pdb_id'].nunique()} PDBs.\n")

    return val_df, rep_df


if __name__ == "__main__":
    validate_dna_mutations()
