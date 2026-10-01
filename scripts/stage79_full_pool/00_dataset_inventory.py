"""
Stage 79 - Script 00: Comprehensive Repository Dataset Inventory
Searches across data/, results/, shared assets, and manifests to catalog every
mutation dataset, observation table, dynamic structural asset, and experimental record.
Outputs:
  results/stage79/STAGE79_RAW_INVENTORY.json
"""
import os
import glob
import json
import pandas as pd

def inspect_file(filepath):
    stat = os.stat(filepath)
    info = {
        'path': filepath.replace('\\', '/'),
        'size_bytes': stat.st_size,
        'format': os.path.splitext(filepath)[1].lower(),
        'rows': 0,
        'cols': 0,
        'columns': [],
        'has_pdb': False,
        'has_mutation': False,
        'has_ddg': False
    }
    try:
        if filepath.endswith('.parquet'):
            df = pd.read_parquet(filepath)
            info['rows'] = len(df)
            info['cols'] = len(df.columns)
            info['columns'] = df.columns.tolist()
        elif filepath.endswith('.csv') or filepath.endswith('.tsv'):
            sep = '\t' if filepath.endswith('.tsv') else ','
            # sample first to check columns and row count
            df = pd.read_csv(filepath, sep=sep, low_memory=False)
            info['rows'] = len(df)
            info['cols'] = len(df.columns)
            info['columns'] = df.columns.tolist()
        elif filepath.endswith('.npz'):
            npz = pd.np.load(filepath, allow_pickle=True)
            info['rows'] = len(npz.files)
            info['cols'] = 0
            info['columns'] = npz.files[:10]
        elif filepath.endswith('.npy'):
            npy = pd.np.load(filepath, allow_pickle=True)
            info['rows'] = npy.shape[0] if hasattr(npy, 'shape') else 0
            info['cols'] = npy.shape[1] if hasattr(npy, 'shape') and len(npy.shape) > 1 else 1
            info['columns'] = []
            
        col_lower = [c.lower() for c in info['columns']]
        info['has_pdb'] = any(k in col_lower for k in ['pdb_id', 'pdb', 'pdbid'])
        info['has_mutation'] = any(k in col_lower for k in ['mutation_id', 'mutation_raw', 'canonical_mutation_key', 'wild_type', 'wt_entity'])
        info['has_ddg'] = any(k in col_lower for k in ['ddg', 'normalized_ddg', 'normalized_label', 'experimental_ddg_raw', 'y_true'])
    except Exception as e:
        info['error'] = str(e)
    return info

def main():
    print("=== Stage 79 - Step 00: Comprehensive Dataset Inventory ===")
    os.makedirs("results/stage79", exist_ok=True)
    
    candidate_patterns = [
        "data/unified_2026/**/*.csv",
        "data/unified_2026/**/*.parquet",
        "data/unified_2026/**/*.npz",
        "data/unified_2026/**/*.npy",
        "data/expanded/*.csv",
        "data/processed/*.csv",
        "data/processed/*.parquet",
        "data/shared_stage_assets/*.*",
        "data/stage78_secure_benchmark/*.parquet",
        "results/stage76/*.parquet",
        "results/stage76/*.csv",
        "results/stage77/*.parquet",
        "results/stage77/*.csv",
        "results/stage78/*.parquet",
        "results/stage78/*.csv",
        "results/unified_2026/*.csv"
    ]
    
    all_files = []
    for pat in candidate_patterns:
        all_files.extend(glob.glob(pat, recursive=True))
        
    all_files = sorted(list(set(all_files)))
    print(f"  Identified {len(all_files)} potential data files across target patterns.")
    
    inventory = []
    for fp in all_files:
        if 'secure_benchmark_labels' in fp or '__pycache__' in fp or '.pytest_cache' in fp:
            continue
        info = inspect_file(fp)
        inventory.append(info)
        
    out_json = "results/stage79/STAGE79_RAW_INVENTORY.json"
    with open(out_json, "w") as f:
        json.dump(inventory, f, indent=2)
    print(f"  Saved raw inventory ({len(inventory)} entries) -> {out_json}")

if __name__ == "__main__":
    main()
