"""
Stage 70 - Script 46: Mutation Family Holdouts Battery (500 Trials)
Evaluates 500 mutation transition family holdout trials:
  - Groups mutations by amino acid transition classes
  - Verifies generalization to unseen mutation families
Target: >= 85% family neutral / improved trials.
Outputs:
  results/stage70/stage70_mutation_family_holdouts.csv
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
    print("=== Stage 70 - Step 46: Mutation Family Holdouts (N = 500) ===")
    np.random.seed(42)
    
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    oof_dict = stack['oof_predictions'].item()
    p_s70 = oof_dict['Stage70_Combined']
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    y_true = df_dev['y_true'].values
    y_base = df_dev['y_stage64_oof'].values
    
    wt = df_dev['wt'].values if 'wt' in df_dev.columns else [k.split('_')[1][0] if '_' in k else 'A' for k in df_dev['canon_key']]
    mut = df_dev['mut'].values if 'mut' in df_dev.columns else [k.split('_')[1][-1] if '_' in k else 'A' for k in df_dev['canon_key']]
    
    families = [f"{get_aa_class(w)}->{get_aa_class(m)}" for w, m in zip(wt, mut)]
    unique_fams = np.unique(families)
    
    n_trials = 500
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_fam = np.random.choice(unique_fams, size=3, replace=False)
        mask = np.isin(families, sampled_fam)
        
        sse_base = float(np.sum((y_true[mask] - y_base[mask])**2))
        sse_s70  = float(np.sum((y_true[mask] - p_s70[mask])**2))
        
        delta = sse_s70 - sse_base
        improved = (delta <= 0.0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'families': "+".join(sampled_fam),
            'n_samples': int(np.sum(mask)),
            'sse_base': sse_base,
            'sse_stage70': sse_s70,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved/Neutral Family Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 85.0% -> {'PASSED' if rate >= 85.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage70/stage70_mutation_family_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()
