"""
Stage 2 - Step 2: Download & Cache Expanded Training Pool PDBs
Fetches crystal structures for all 258 unique complexes in data/expanded/expanded_train_pool.csv.
Stores them exclusively in data/raw/expanded_pdbs/ to ensure zero contamination with benchmark files.
"""

import os
import sys
import shutil
import urllib.request
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

def download_single_pdb(pdb_id, dest_dir, pempni_dir):
    pdb_upper = pdb_id.upper()
    pdb_lower = pdb_id.lower()
    target_path = os.path.join(dest_dir, f"{pdb_lower}.pdb")
    
    # If already downloaded and non-empty, skip
    if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
        return pdb_upper, 'CACHED', os.path.getsize(target_path)
        
    # Check if present in PEMPNI
    pempni_pdb = os.path.join(pempni_dir, f"{pdb_upper}.pdb")
    if os.path.exists(pempni_pdb) and os.path.getsize(pempni_pdb) > 1000:
        shutil.copy2(pempni_pdb, target_path)
        return pdb_upper, 'FROM_PEMPNI', os.path.getsize(target_path)
        
    # Download from RCSB PDB
    url = f"https://files.rcsb.org/download/{pdb_upper}.pdb"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    req = urllib.request.Request(url, headers=headers)
    
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                if resp.status == 200:
                    content = resp.read()
                    if len(content) > 500:
                        with open(target_path, 'wb') as f:
                            f.write(content)
                        return pdb_upper, 'DOWNLOADED_RCSB', len(content)
        except Exception as e:
            if attempt == 2:
                return pdb_upper, f'FAILED: {str(e)}', 0

    return pdb_upper, 'FAILED_MAX_RETRIES', 0

def main():
    print("================================================================================")
    print("STAGE 2 - STEP 2: DOWNLOAD & CACHE EXPANDED TRAINING PDB STRUCTURES")
    print("================================================================================")
    
    train_csv = "data/expanded/expanded_train_pool.csv"
    dest_dir = "data/raw/expanded_pdbs"
    pempni_dir = "data/temp/PEMPNI/WT_PDB"
    os.makedirs(dest_dir, exist_ok=True)
    
    df = pd.read_csv(train_csv)
    unique_pdbs = sorted(list(set(df['pdb_id'].str.upper())))
    print(f"Total unique PDB complexes to acquire: {len(unique_pdbs)}")
    
    results = {}
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(download_single_pdb, p, dest_dir, pempni_dir): p for p in unique_pdbs}
        for fut in as_completed(futures):
            pdb, status, size = fut.result()
            results[pdb] = (status, size)
            
    success_count = sum(1 for s, _ in results.values() if 'DOWNLOADED' in s or 'CACHED' in s or 'FROM_PEMPNI' in s)
    failed = [p for p, (s, _) in results.items() if 'FAILED' in s]
    
    print(f"\nSuccessfully acquired: {success_count}/{len(unique_pdbs)} PDB structures.")
    if failed:
        print(f"Warning: {len(failed)} PDBs failed to download: {failed}")
    else:
        print("All 258 PDB structures are present in data/raw/expanded_pdbs/!")

if __name__ == '__main__':
    main()
