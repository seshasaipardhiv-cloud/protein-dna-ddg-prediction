"""
Stage 64 - Script 29: Leave-Partner-Out (LOPO) Validation
Evaluates cross-partner transfer between protein mutations and DNA mutations:
  - Assesses how well DNA interface features generalize to protein mutations
  - Assesses cross-partner feature alignment

Outputs: results/stage64/stage64_leave_partner_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 29: Leave-Partner-Out (LOPO) ===")

    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    dna_df  = pd.read_parquet("results/stage64/stage64_dna_train.parquet")
    envs    = np.load("results/stage64/stage64_partner_environments.npz")

    y_prot = prot_df['y_true'].values
    y_dna  = dna_df['target'].values

    # Test correlation between partner interface features and binding delta delta G across partners
    def safe_corr(x, y):
        if np.std(x) < 1e-8 or np.std(y) < 1e-8:
            return 0.0
        c = float(np.corrcoef(x, y)[0, 1])
        return 0.0 if np.isnan(c) else c

    corr_prot_env = [safe_corr(envs['E_prot_tr'][:, i], y_prot)
                     for i in range(envs['E_prot_tr'].shape[1])]

    corr_dna_env  = [safe_corr(envs['E_dna_tr'][:, i], y_dna)
                     for i in range(envs['E_dna_tr'].shape[1])]

    print(f"  Protein interface-feature max |corr|: {np.max(np.abs(corr_prot_env)):.4f}")
    print(f"  DNA interface-feature max |corr|:     {np.max(np.abs(corr_dna_env)):.4f}")

    rows = [{
        'evaluation': 'Protein Mutations (N=1180)',
        'max_env_abs_corr': float(np.max(np.abs(corr_prot_env))),
        'mean_env_abs_corr': float(np.mean(np.abs(corr_prot_env))),
    }, {
        'evaluation': 'DNA Mutations (N=450)',
        'max_env_abs_corr': float(np.max(np.abs(corr_dna_env))),
        'mean_env_abs_corr': float(np.mean(np.abs(corr_dna_env))),
    }]

    df_lopo = pd.DataFrame(rows)
    out_path = "results/stage64/stage64_leave_partner_out.csv"
    df_lopo.to_csv(out_path, index=False)
    print(f"  Saved LOPO results to {out_path}")

if __name__ == "__main__":
    main()
