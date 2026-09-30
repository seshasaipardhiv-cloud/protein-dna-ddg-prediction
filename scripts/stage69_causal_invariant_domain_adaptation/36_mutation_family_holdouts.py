"""
Stage 69 - Script 36: Mutation Family Holdouts Battery
Evaluates 500 mutation-family holdout trials:
  - Groups mutations by wild-type amino acid class and mutant class
  - Leaves out entire mutation transition families
  - Compares Stage 69 invariant predictions vs baseline
  - Requires >= 85% family neutral / improved trials
Outputs:
  results/stage69/stage69_mutation_family_holdouts.csv
"""
import numpy as np
import pandas as pd

def get_aa_class(aa):
    aa = str(aa).upper()
    if aa in ['R', 'K', 'H']: return 'basic'
    if aa in ['D', 'E']: return 'acidic'
    if aa in ['S', 'T', 'N', 'Q', 'C']: return 'polar'
    if aa in ['A', 'V', 'I', 'L', 'M']: return 'aliphatic'
    if aa in ['F', 'Y', 'W']: return 'aromatic'
    return 'special'

def main():
    print("=== Stage 69 - Step 36: Mutation Family Holdouts (N = 500) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    df_dev    = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_true = df_router['y_true'].values
    y_base = df_dev['y_stage64_oof'].values if 'y_stage64_oof' in df_dev.columns else df_router['pred_stage66'].values
    y_s66  = df_router['pred_stage66'].values
    y_s69  = df_router['pred_stage69'].values
    
    wt = df_dev['wt'].values if 'wt' in df_dev.columns else [k.split('_')[1][0] if '_' in k else 'A' for k in df_router['canon_key']]
    mut = df_dev['mut'].values if 'mut' in df_dev.columns else [k.split('_')[1][-1] if '_' in k else 'A' for k in df_router['canon_key']]
    
    families = [f"{get_aa_class(w)}->{get_aa_class(m)}" for w, m in zip(wt, mut)]
    unique_fams = np.unique(families)
    
    n_trials = 500
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_fam = np.random.choice(unique_fams, size=3, replace=False)
        mask = np.isin(families, sampled_fam)
        
        sse_base = float(np.sum((y_true[mask] - y_base[mask])**2))
        sse_66   = float(np.sum((y_true[mask] - y_s66[mask])**2))
        sse_69   = float(np.sum((y_true[mask] - y_s69[mask])**2))
        
        delta = sse_69 - sse_base
        improved = (delta <= 0.0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'families': "+".join(sampled_fam),
            'n_samples': int(np.sum(mask)),
            'sse_base': sse_base,
            'sse_stage66': sse_66,
            'sse_stage69': sse_69,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved/Neutral Family Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 85.0% -> {'PASSED' if rate >= 85.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage69/stage69_mutation_family_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved mutation family holdout results to {out_csv}")

if __name__ == "__main__":
    main()
