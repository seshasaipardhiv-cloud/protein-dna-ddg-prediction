"""
06_ingest_pda_mutpred.py
Ingest PDA-MutPred 2026 dataset (1,169 protein mutations, 256 PDB complexes)
from raw HTML table assets (training: 894, blind test: 101, external test: 174).
Captures strand classification, functional annotation, and external positive-destabilizing sign convention.
"""

import os
import re
import pandas as pd
from bs4 import BeautifulSoup

def ingest_pda_mutpred():
    print("=== [STEP 06] Ingesting PDA-MutPred 2026 Benchmark Cohorts ===")
    html_path = "data/raw/pdamutpred_dataset.html"
    if not os.path.exists(html_path):
        raise FileNotFoundError(f"Missing PDA-MutPred HTML file: {html_path}")
    
    with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    tables = soup.find_all("table", {"id": "customers"})
    if len(tables) < 3:
        raise ValueError(f"Expected at least 3 customer tables in PDA-MutPred HTML, found {len(tables)}")
    
    cohort_names = [
        "PDA_MUTPRED_TRAIN",
        "PDA_MUTPRED_BLIND_TEST",
        "PDA_MUTPRED_EXTERNAL_TEST"
    ]

    all_records = []

    for tbl_idx, (tbl, cohort_name) in enumerate(zip(tables[:3], cohort_names)):
        rows = tbl.find_all("tr")
        print(f"Table {tbl_idx} ({cohort_name}): {len(rows)} rows")
        
        for r_idx, r in enumerate(rows[1:], start=1):
            tds = [td.get_text(strip=True) for td in r.find_all(["td", "th"])]
            if len(tds) < 6:
                continue
            
            s_no = tds[0]
            pdb = tds[1].upper().strip()
            mut_str = tds[2].strip()
            strand = tds[3].strip()
            function_class = tds[4].strip()
            ddg_val = float(tds[5])

            m = re.match(r"^([A-Za-z])([0-9]+)([A-Za-z])$", mut_str)
            if m:
                wt = m.group(1).upper()
                pos = int(m.group(2))
                mut = m.group(3).upper()
            else:
                wt, pos, mut = None, None, None

            all_records.append({
                "source_id": "PDA_MUTPRED_2026",
                "source_record_id": f"{cohort_name}_{s_no}",
                "dataset_name": cohort_name,
                "pdb_id": pdb,
                "chain_id": "A",  # Default PDB chain, refined in 13_map_structures
                "partner_chain_ids": "DNA",
                "mutation_raw": mut_str,
                "mutation_canonical": f"{wt}{pos}{mut}" if wt else mut_str,
                "mutation_type": "protein_single_point",
                "wt_entity": wt,
                "pos": pos,
                "mut_entity": mut,
                "raw_label": ddg_val,
                "raw_label_unit": "kcal/mol",
                "raw_label_definition": "ΔΔG_external",
                "source_sign_convention": "external_positive_destabilizing",
                "temperature_k": 298.15,
                "ph": 7.0,
                "ionic_strength_m": None,
                "experimental_method": "ProNAB curated literature",
                "pmid": None,
                "doi": "10.1016/j.ijbiomac.2026.153205",
                "dna_strand": strand,
                "protein_function_class": function_class,
                "pda_cohort": cohort_name
            })

    df = pd.DataFrame(all_records)
    out_path = "data/unified_2026/ingested_pda_mutpred.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} PDA-MutPred records to {out_path} across {df['pdb_id'].nunique()} PDBs.")
    print(f"  Train: {(df['pda_cohort']=='PDA_MUTPRED_TRAIN').sum()}, Blind: {(df['pda_cohort']=='PDA_MUTPRED_BLIND_TEST').sum()}, External: {(df['pda_cohort']=='PDA_MUTPRED_EXTERNAL_TEST').sum()}\n")
    return df


if __name__ == "__main__":
    ingest_pda_mutpred()
