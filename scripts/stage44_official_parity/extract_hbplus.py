"""
Stage 44: Exact HBplus Extractor.
Extracts:
  - diff_donor (difference in hydrogen bond donor count at the mutated residue position)
Following official pdpredict_new_github.py lines 928-973.
"""

import os
import subprocess
import pandas as pd

AA_3TO1 = {
    'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K',
    'ILE': 'I', 'PRO': 'P', 'THR': 'T', 'PHE': 'F', 'ASN': 'N',
    'GLY': 'G', 'HIS': 'H', 'LEU': 'L', 'ARG': 'R', 'TRP': 'W',
    'ALA': 'A', 'VAL': 'V', 'GLU': 'E', 'TYR': 'Y', 'MET': 'M'
}
AA_1TO3 = {v: k for k, v in AA_3TO1.items()}

def parse_hb2_donor(hb2_path, chain, resnum, aa_1letter):
    """
    Parses hb2 output to count donor lines matching:
      chain + f"{resnum:04d}" + "-" + AA_1TO3[aa_1letter]
    """
    if not os.path.exists(hb2_path):
        return 0
    target_tag = f"{chain}{resnum:04d}-{AA_1TO3.get(aa_1letter.upper(), '')}"
    count = 0
    with open(hb2_path, 'r') as f:
        k = 1
        for line in f:
            if "dist" in line:
                k = 0
            if k == 0:
                parts = line.split()
                if len(parts) > 0 and parts[0] == target_tag:
                    count += 1
    return count

def run_hbplus(pdb_path, hbplus_executable="hbplus"):
    """
    Runs:
      ./hbplus <pdb_path>
    Producing <base_name>.hb2
    """
    if os.path.exists(hbplus_executable):
        try:
            subprocess.run([hbplus_executable, pdb_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            base_name = os.path.splitext(pdb_path)[0]
            return f"{base_name}.hb2"
        except Exception:
            pass
    return None

if __name__ == '__main__':
    train_path = 'data/stage44_official/train_new.csv'
    df = pd.read_csv(train_path, low_memory=False)
    df.columns = df.columns.str.replace("ddg_y", "ddg")
    df = df.loc[(df["ddg"] >= -7) & (df["ddg"] <= 7)]
    df_ds = df.loc[df['strand_y'] == 'Double']
    print(f"diff_donor in train_new: N={len(df_ds)}, Mean={df_ds['diff_donor'].mean():.4f}, Min={df_ds['diff_donor'].min()}, Max={df_ds['diff_donor'].max()}")
