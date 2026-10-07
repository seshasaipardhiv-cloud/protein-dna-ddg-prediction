"""
004_mutation_leakage.py
Stage 27 Script 004: Forensic Dissection of the 65 Homodimeric Twin-Chain Leakage Events

Section 6 Requirements:
- Pinpoint every single biological mutation that leaked across train/test folds in Stage 26:
  * Biological mutation key
  * WT PDB and mutant PDB
  * Training chain ID
  * Evaluation chain ID
  * Experimental ddG similarity
- Show how the random K-fold allowed the model to memorize target values across twin chains.
- Output: results/stage27/STAGE27_MUTATION_LEAKAGE_FORENSICS.csv
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import KFold

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 004: HOMODIMERIC TWIN-CHAIN LEAKAGE DISSECTION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_eval = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")

    kf_fam = KFold(n_splits=5, shuffle=True, random_state=42)
    leaked_events = []

    for f_idx, (tr, te) in enumerate(kf_fam.split(df_eval)):
        tr_df = df_eval.iloc[tr]
        te_df = df_eval.iloc[te]

        tr_bio_map = tr_df.groupby('biological_mutation_key').agg({
            'protein_chain': lambda s: list(s.unique()),
            'pair_id': lambda s: list(s.unique()),
            'measured_ddg': 'mean'
        }).to_dict(orient='index')

        for _, row in te_df.iterrows():
            bmk = row['biological_mutation_key']
            if bmk in tr_bio_map:
                tr_info = tr_bio_map[bmk]
                leaked_events.append({
                    "fold": f_idx,
                    "biological_mutation_key": bmk,
                    "WT_PDB": row['WT_PDB'],
                    "test_pair_id": row['pair_id'],
                    "test_chain": row['protein_chain'],
                    "test_measured_ddg": row['measured_ddg'],
                    "train_sibling_chains": tr_info['protein_chain'],
                    "train_sibling_pairs": tr_info['pair_id'],
                    "train_sibling_ddg": tr_info['measured_ddg'],
                    "ddg_target_difference": abs(row['measured_ddg'] - tr_info['measured_ddg']),
                    "leakage_nature": "IDENTICAL_BIOLOGICAL_MUTATION_ON_TWIN_HOMODIMER_CHAIN"
                })

    df_leaks = pd.DataFrame(leaked_events)
    out_csv = RESULTS_DIR / "STAGE27_MUTATION_LEAKAGE_FORENSICS.csv"
    df_leaks.to_csv(out_csv, index=False)

    print(f"Isolated {len(df_leaks)} cross-fold leakage events.")
    print(f"Mean target discrepancy between twin chains: {df_leaks['ddg_target_difference'].mean():.4f} kcal/mol")
    print(f"Saved forensic breakdown to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
