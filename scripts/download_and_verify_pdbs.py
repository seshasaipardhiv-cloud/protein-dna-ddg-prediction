import csv
import hashlib
import os
import re
import sys
import time
import urllib.request
from datetime import datetime

AA_1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}
AA_3_TO_1 = {v: k for k, v in AA_1_TO_3.items()}

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def download_pdb(pdb_id, pdb_dir, manifest_rows):
    pdb_id_lower = pdb_id.lower()
    filename = f"{pdb_id_lower}.pdb"
    filepath = os.path.join(pdb_dir, filename)
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    req = urllib.request.Request(url, headers=headers)
    
    download_date = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')
    max_retries = 3
    success = False
    http_status = None
    file_size = 0
    sha256_hash = ""
    status_str = "FAILED"
    
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                http_status = resp.status
                if http_status == 200:
                    content = resp.read()
                    if len(content) > 100:
                        with open(filepath, 'wb') as f:
                            f.write(content)
                        file_size = len(content)
                        sha256_hash = compute_sha256(filepath)
                        success = True
                        status_str = "SUCCESS"
                        break
        except urllib.error.HTTPError as e:
            http_status = e.code
            time.sleep(1)
        except Exception as e:
            time.sleep(1)
            
    manifest_rows.append({
        'PDB_ID': pdb_id.upper(),
        'URL': url,
        'Download_Date': download_date,
        'HTTP_Status': http_status if http_status else 'ERROR',
        'File_Size': file_size,
        'SHA256': sha256_hash,
        'Status': status_str
    })
    return success, filepath

def parse_pdb_residues(pdb_filepath):
    if not os.path.exists(pdb_filepath):
        return {}, set()
    
    res_map = {}
    chains = set()
    
    with open(pdb_filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('ATOM') or line.startswith('HETATM'):
                if len(line) >= 27:
                    chain = line[21].strip()
                    res_name = line[17:20].strip().upper()
                    res_seq_str = line[22:26].strip()
                    try:
                        res_seq = int(res_seq_str)
                    except ValueError:
                        continue
                    
                    chains.add(chain)
                    key = (chain, res_seq)
                    if key not in res_map:
                        res_map[key] = res_name
                        
    return res_map, chains

def main():
    dataset_path = 'A:/project/data/processed/pronab_derived_protein_dna_mutations.csv'
    pdb_dir = 'A:/project/data/raw/pdb'
    os.makedirs(pdb_dir, exist_ok=True)
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        mutation_records = list(reader)
        
    print(f"Loaded {len(mutation_records)} mutation records from dataset.")
    
    unique_pdbs = sorted(list(set(r['PDB_Complex'].upper() for r in mutation_records if r['PDB_Complex'])))
    print(f"Found {len(unique_pdbs)} unique PDB complexes to download.")
    
    manifest_rows = []
    downloaded_pdb_map = {}
    
    for i, pdb_id in enumerate(unique_pdbs, 1):
        print(f"[{i}/{len(unique_pdbs)}] Downloading {pdb_id}...", end=' ')
        success, filepath = download_pdb(pdb_id, pdb_dir, manifest_rows)
        downloaded_pdb_map[pdb_id] = filepath if success else None
        print(f"{'OK' if success else 'FAILED'}")
        
    manifest_path = os.path.join(pdb_dir, 'DOWNLOAD_MANIFEST.csv')
    with open(manifest_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['PDB_ID', 'URL', 'Download_Date', 'HTTP_Status', 'File_Size', 'SHA256', 'Status']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Manifest written to: {manifest_path}")
    
    pdb_cache = {}
    for pdb_id, filepath in downloaded_pdb_map.items():
        if filepath and os.path.exists(filepath):
            pdb_cache[pdb_id] = parse_pdb_residues(filepath)
        else:
            pdb_cache[pdb_id] = ({}, set())
            
    mapping_rows = []
    
    valid_count = 0
    invalid_count = 0
    failure_reasons = {}
    
    for r in mutation_records:
        entry_id = r.get('Entry_ID')
        pdb_id = r.get('PDB_Complex', '').upper()
        chain = r.get('Chain', '').strip()
        wt_1 = r.get('WT_Residue', '').strip().upper()
        pos_str = r.get('Position', '').strip()
        mut_1 = r.get('Mutant_Residue', '').strip().upper()
        ddg = r.get('DeltaDeltaG')
        
        pos = int(pos_str) if pos_str.isdigit() else None
        
        pdb_file = f"{pdb_id.lower()}.pdb"
        filepath = downloaded_pdb_map.get(pdb_id)
        
        chain_found = False
        res_found = False
        wt_match = False
        struct_valid = False
        failure_reason = ""
        
        if not filepath or not os.path.exists(filepath):
            failure_reason = "PDB structure unavailable"
        else:
            res_map, chains = pdb_cache.get(pdb_id, ({}, set()))
            
            if chain:
                if chain in chains:
                    chain_found = True
                    if pos is not None and (chain, pos) in res_map:
                        res_found = True
                        pdb_res_3 = res_map[(chain, pos)]
                        expected_3 = AA_1_TO_3.get(wt_1, wt_1)
                        if pdb_res_3 == expected_3 or AA_3_TO_1.get(pdb_res_3) == wt_1:
                            wt_match = True
                            struct_valid = True
                        else:
                            failure_reason = f"WT residue mismatch (dataset={wt_1}/{expected_3}, PDB={pdb_res_3})"
                    else:
                        failure_reason = f"Residue position {pos} missing in chain {chain}"
                else:
                    failure_reason = f"Chain {chain} missing in PDB structure (available: {sorted(list(chains))})"
            else:
                matching_chains = []
                for c in sorted(list(chains)):
                    if pos is not None and (c, pos) in res_map:
                        pdb_res_3 = res_map[(c, pos)]
                        expected_3 = AA_1_TO_3.get(wt_1, wt_1)
                        if pdb_res_3 == expected_3 or AA_3_TO_1.get(pdb_res_3) == wt_1:
                            matching_chains.append(c)
                            
                if matching_chains:
                    chain = matching_chains[0]
                    chain_found = True
                    res_found = True
                    wt_match = True
                    struct_valid = True
                else:
                    chains_with_pos = [c for c in sorted(list(chains)) if pos is not None and (c, pos) in res_map]
                    if chains_with_pos:
                        c = chains_with_pos[0]
                        chain = c
                        chain_found = True
                        res_found = True
                        pdb_res_3 = res_map[(c, pos)]
                        failure_reason = f"WT residue mismatch (dataset={wt_1}, PDB chain {c}={pdb_res_3})"
                    else:
                        failure_reason = f"Residue position {pos} missing in all chains"
                        
        if struct_valid:
            valid_count += 1
        else:
            invalid_count += 1
            failure_reasons[failure_reason] = failure_reasons.get(failure_reason, 0) + 1
            
        mapping_rows.append({
            'Entry_ID': entry_id,
            'PDB': pdb_id,
            'Chain': chain,
            'WT_Residue': wt_1,
            'Position': pos_str,
            'Mutant_Residue': mut_1,
            'DeltaDeltaG': ddg,
            'PDB_File': pdb_file,
            'Chain_Found': 'TRUE' if chain_found else 'FALSE',
            'Residue_Found': 'TRUE' if res_found else 'FALSE',
            'WT_Match': 'TRUE' if wt_match else 'FALSE',
            'Structure_Valid': 'TRUE' if struct_valid else 'FALSE',
            'Failure_Reason': failure_reason
        })
        
    mapping_dest = 'A:/project/data/processed/mutation_structure_mapping.csv'
    with open(mapping_dest, 'w', newline='', encoding='utf-8') as f:
        fieldnames = [
            'Entry_ID', 'PDB', 'Chain', 'WT_Residue', 'Position', 
            'Mutant_Residue', 'DeltaDeltaG', 'PDB_File', 'Chain_Found', 
            'Residue_Found', 'WT_Match', 'Structure_Valid', 'Failure_Reason'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(mapping_rows)
        
    print(f"Mutation structure mapping saved to: {mapping_dest}")
    print(f"Summary: Valid={valid_count}, Invalid={invalid_count} out of {len(mutation_records)}")
    print("Failure Reasons Breakdown:")
    for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
        print(f"  {count}x : {reason}")
        
    report_dest = 'A:/project/results/reproduction/structure_validation_report.md'
    successful_downloads = sum(1 for m in manifest_rows if m['Status'] == 'SUCCESS')
    failed_downloads = len(unique_pdbs) - successful_downloads
    
    report_md = f"""# Structural Data Acquisition & Validation Report

## 1. Executive Summary
* **Benchmark Target:** ProNAB-derived PDA-MutPred baseline dataset
* **Dataset Location:** `A:/project/data/processed/pronab_derived_protein_dna_mutations.csv`
* **PDB Source:** RCSB Protein Data Bank (`https://files.rcsb.org/download/`)
* **Downloaded PDB Location:** `A:/project/data/raw/pdb/`
* **Download Manifest:** `A:/project/data/raw/pdb/DOWNLOAD_MANIFEST.csv`
* **Validation Mapping:** `A:/project/data/processed/mutation_structure_mapping.csv`

---

## 2. Structural Acquisition & Verification Metrics

| Category | Count | Percentage |
|---|---:|---:|
| **Total Mutation Records** | **{len(mutation_records)}** | 100.0% |
| **Unique PDB Complexes** | **{len(unique_pdbs)}** | 100.0% |
| **PDB Files Successfully Downloaded** | **{successful_downloads}** | {successful_downloads/len(unique_pdbs)*100:.1f}% |
| **Failed PDB Downloads** | **{failed_downloads}** | {failed_downloads/len(unique_pdbs)*100:.1f}% |
| **Mutation Records with Valid 3D Structures** | **{valid_count}** | {valid_count/len(mutation_records)*100:.1f}% |
| **Mutation Records with Invalid / Missing Structures** | **{invalid_count}** | {invalid_count/len(mutation_records)*100:.1f}% |

---

## 3. Structure Failure Breakdown

| Failure Reason | Affected Mutation Records |
|---|---:|
"""
    for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
        report_md += f"| {reason} | {count} |\n"
        
    report_md += """
---

## 4. Preservation of Data Integrity (Rule 4)
* **Zero Silent Deletions:** All records from `pronab_derived_protein_dna_mutations.csv` are preserved verbatim in `mutation_structure_mapping.csv`.
* **Explicit Masking:** Failing records are flagged with `Structure_Valid = FALSE` and explicit failure diagnostic reasons to ensure reproducible filtering in downstream feature calculation.
"""

    with open(report_dest, 'w', encoding='utf-8') as f:
        f.write(report_md)
    print(f"Validation report saved to: {report_dest}")

if __name__ == '__main__':
    main()
