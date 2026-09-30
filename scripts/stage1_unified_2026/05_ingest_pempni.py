"""
05_ingest_pempni.py
Ingest PEMPNI protein-DNA datasets (MPD276 and MPD48).
Quarantine protein-RNA datasets (MPR233 and MPR79) with explicit reason 'RNA_NUCLEIC_ACID_TYPE'.
Tracks raw sign convention (external: positive destabilizing).
"""

import os
import re
import pandas as pd

def ingest_pempni():
    print("=== [STEP 05] Ingesting PEMPNI Benchmarks (MPD276 & MPD48) ===")
    pempni_dir = "data/temp/PEMPNI/datasets"
    
    mpd276_path = os.path.join(pempni_dir, "MPD276.txt")
    mpd48_path = os.path.join(pempni_dir, "MPD48.txt")
    mpr233_path = os.path.join(pempni_dir, "MPR233.txt")
    mpr79_path = os.path.join(pempni_dir, "MPR79.txt")

    records = []
    
    for fn, cohort_name in [(mpd276_path, "PEMPNI_MPD276"), (mpd48_path, "PEMPNI_MPD48")]:
        if not os.path.exists(fn):
            print(f"Warning: {fn} not found.")
            continue
        with open(fn, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    key_str = parts[0].strip()
                    val = float(parts[1])
                    
                    # Parse key: e.g. 1BP7_A_Q26A
                    kp = key_str.split("_")
                    if len(kp) >= 3:
                        pdb = kp[0].upper().strip()
                        chain = kp[1].strip()
                        mut_str = kp[2].strip()
                        
                        m = re.match(r"^([A-Z])([0-9]+)([A-Z])$", mut_str)
                        if m:
                            wt = m.group(1)
                            pos = int(m.group(2))
                            mut = m.group(3)
                        else:
                            wt, pos, mut = None, None, None
                    else:
                        pdb, chain, mut_str, wt, pos, mut = "UNKNOWN", "A", key_str, None, None, None

                    records.append({
                        "source_id": "PEMPNI",
                        "source_record_id": key_str,
                        "dataset_name": cohort_name,
                        "pdb_id": pdb,
                        "chain_id": chain,
                        "partner_chain_ids": "DNA",
                        "mutation_raw": mut_str,
                        "mutation_canonical": f"{wt}{pos}{mut}" if wt else mut_str,
                        "mutation_type": "protein_single_point",
                        "wt_entity": wt,
                        "pos": pos,
                        "mut_entity": mut,
                        "raw_label": val,
                        "raw_label_unit": "kcal/mol",
                        "raw_label_definition": "ΔΔG_external",
                        "source_sign_convention": "external_positive_destabilizing",
                        "temperature_k": 298.15,
                        "ph": 7.0,
                        "ionic_strength_m": None,
                        "experimental_method": "Literature / ProNIT derived",
                        "pmid": None,
                        "doi": "10.1093/bib/bbaa300"
                    })

    df = pd.DataFrame(records)
    out_path = "data/unified_2026/ingested_pempni_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} PEMPNI protein-DNA records to {out_path} across {df['pdb_id'].nunique()} PDBs.")

    # Quarantine RNA datasets MPR233 and MPR79
    quarantine_records = []
    for rna_fn, rna_cohort in [(mpr233_path, "PEMPNI_MPR233"), (mpr79_path, "PEMPNI_MPR79")]:
        if os.path.exists(rna_fn):
            with open(rna_fn, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        quarantine_records.append({
                            "source_id": "PEMPNI",
                            "source_record_id": parts[0],
                            "pdb_id": parts[0].split("_")[0] if "_" in parts[0] else parts[0],
                            "raw_mutation": parts[0].split("_")[-1] if "_" in parts[0] else parts[0],
                            "raw_na_type": "RNA",
                            "quarantine_reason": "RNA_NUCLEIC_ACID_TYPE",
                            "details": f"Excluded from protein-DNA dataset. Original cohort={rna_cohort}"
                        })

    q_df = pd.DataFrame(quarantine_records)
    out_q = "data/unified_2026/quarantine_pempni.csv"
    q_df.to_csv(out_q, index=False)
    print(f"Quarantined {len(q_df)} PEMPNI RNA records to {out_q}.\n")

    return df


if __name__ == "__main__":
    ingest_pempni()
