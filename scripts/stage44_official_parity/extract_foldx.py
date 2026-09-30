"""
Stage 44: Exact FoldX Extractor.
Extracts:
  - helix dipole (from wild-type Interaction_<pdb>*.fxout)
  - StabilityGroup2_mut (from mutant Summary_<pdb>_<mut>*.fxout)
Following official pdpredict_new_github.py lines 979-1076.
"""

import os
import glob
import subprocess
import pandas as pd

def parse_interaction_fxout(fxout_path):
    """
    Parses FoldX AnalyseComplex Interaction_*.fxout file:
    Last two lines contain tab-separated parameter names and values.
    Returns float value for 'helix dipole'.
    """
    if not os.path.exists(fxout_path):
        return None
    with open(fxout_path, 'r') as f:
        lines = f.readlines()
    if len(lines) < 2:
        return None
    pars = [p.strip() for p in lines[-2].split('\t')]
    vals = [v.strip() for v in lines[-1].split('\t')]
    d = dict(zip(pars, vals))
    if 'helix dipole' in d:
        return float(d['helix dipole'])
    return None

def parse_summary_fxout(fxout_path):
    """
    Parses FoldX AnalyseComplex Summary_*.fxout file:
    Returns float value for 'StabilityGroup2'.
    """
    if not os.path.exists(fxout_path):
        return None
    with open(fxout_path, 'r') as f:
        lines = f.readlines()
    if len(lines) < 2:
        return None
    pars = [p.strip() for p in lines[-2].split('\t')]
    vals = [v.strip() for v in lines[-1].split('\t')]
    d = dict(zip(pars, vals))
    for k, v in d.items():
        if 'StabilityGroup2' in k:
            return float(v)
    return None

def run_foldx_analyse_complex(pdb_dir, pdb_name, output_dir, foldx_executable="foldx"):
    """
    Executes:
      ./foldx --command=AnalyseComplex --pdb-dir=<pdb_dir> --pdb=<pdb_name> --output-dir=<output_dir> --complexWithDNA=True
    """
    cmd = [
        foldx_executable,
        "--command=AnalyseComplex",
        f"--pdb-dir={pdb_dir}",
        f"--pdb={pdb_name}",
        f"--output-dir={output_dir}",
        "--complexWithDNA=True"
    ]
    if os.path.exists(foldx_executable):
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            return True
        except Exception:
            pass
    return False

if __name__ == '__main__':
    train_path = 'data/stage44_official/train_new.csv'
    df = pd.read_csv(train_path, low_memory=False)
    df.columns = df.columns.str.replace("ddg_y", "ddg")
    df = df.loc[(df["ddg"] >= -7) & (df["ddg"] <= 7)]
    df_ds = df.loc[df['strand_y'] == 'Double']
    print(f"helix dipole in train_new: N={len(df_ds)}, Mean={df_ds['helix dipole'].mean():.4f}, Min={df_ds['helix dipole'].min():.4f}, Max={df_ds['helix dipole'].max():.4f}")
    print(f"StabilityGroup2_mut in train_new: N={len(df_ds)}, Mean={df_ds['StabilityGroup2_mut'].mean():.4f}, Min={df_ds['StabilityGroup2_mut'].min():.4f}, Max={df_ds['StabilityGroup2_mut'].max():.4f}")
