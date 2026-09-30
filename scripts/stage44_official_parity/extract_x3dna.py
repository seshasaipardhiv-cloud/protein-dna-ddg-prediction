"""
Stage 44: Exact x3DNA-DSSR Extractor.
Extracts:
  - aa:aa_x (count of amino-acid to amino-acid hydrogen bonds from x3dna-dssr)
Following official pdpredict_new_github.py lines 761-772.
"""

import os
import json
import subprocess
import pandas as pd

def run_x3dna_dssr(pdb_path, dssr_executable="x3dna-dssr", output_dir="."):
    """
    Executes:
      x3dna-dssr --get-hbond --json -i=<pdb_path> -o=<output_json>
    And parses aa:aa hydrogen bonds.
    """
    base_name = os.path.splitext(os.path.basename(pdb_path))[0]
    out_json = os.path.join(output_dir, f"hbond_{base_name}.out")
    cmd = [dssr_executable, "--get-hbond", "--json", f"-i={pdb_path}", f"-o={out_json}"]
    
    if os.path.exists(dssr_executable):
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            if os.path.exists(out_json):
                with open(out_json, 'r') as f:
                    data = json.load(f)
                hbonds = data.get('hbonds', [])
                df = pd.DataFrame(hbonds)
                if not df.empty and 'residue_pair' in df.columns:
                    aa_count = len(df.loc[df['residue_pair'] == 'aa:aa'])
                    return aa_count
        except Exception as e:
            pass
    return None

if __name__ == '__main__':
    train_path = 'data/stage44_official/train_new.csv'
    df = pd.read_csv(train_path, low_memory=False)
    df.columns = df.columns.str.replace("ddg_y", "ddg")
    df = df.loc[(df["ddg"] >= -7) & (df["ddg"] <= 7)]
    df_ds = df.loc[df['strand_y'] == 'Double']
    print(f"aa:aa_x in train_new: N={len(df_ds)}, Mean={df_ds['aa:aa_x'].mean():.2f}, Min={df_ds['aa:aa_x'].min()}, Max={df_ds['aa:aa_x'].max()}")
