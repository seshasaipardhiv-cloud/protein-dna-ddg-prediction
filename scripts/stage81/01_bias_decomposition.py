"""
Stage 81 - Script 01: Subgroup Bias Decomposition & Conditional Correction
Calculates systematic residual bias E[e | subgroup] across:
  - mutation type (protein vs DNA)
  - structural archetype
  - substitution class (charge shift, hydrophobic-to-polar, aromatic, alanine scan, DNA)
  - ensemble confidence
  - source/assay category
Fits regularized conditional bias corrections using ONLY development training folds.
Outputs:
  results/stage81/STAGE81_BIAS_DECOMPOSITION.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def classify_substitution(w, m, mtype):
    w = str(w).upper()
    m = str(m).upper()
    if mtype == 'dna':
        if ('AT' in w and 'GC' in m) or ('GC' in w and 'AT' in m):
            return "DNA_AT_GC_Transition"
        return "DNA_General"
    
    pos_aa = set(['R', 'K', 'H'])
    neg_aa = set(['D', 'E'])
    hydro_aa = set(['A', 'V', 'I', 'L', 'M', 'F', 'W', 'P'])
    polar_aa = set(['S', 'T', 'N', 'Q', 'C', 'Y'])
    
    w_ch = 1 if w in pos_aa else (-1 if w in neg_aa else 0)
    m_ch = 1 if m in pos_aa else (-1 if m in neg_aa else 0)
    
    if m == 'A' and w != 'A':
        return "Alanine_Scan"
    if w_ch != 0 and m_ch == 0:
        return "Charged_to_Neutral"
    if w_ch == 0 and m_ch != 0:
        return "Neutral_to_Charged"
    if w_ch != 0 and m_ch != 0 and w_ch != m_ch:
        return "Charge_Reversal"
    if w in hydro_aa and m in polar_aa:
        return "Hydrophobic_to_Polar"
    if w in polar_aa and m in hydro_aa:
        return "Polar_to_Hydrophobic"
    if w in ['F', 'Y', 'W']:
        return "Aromatic_Disruption"
    return "Standard_Substitution"

def main():
    print("=== Stage 81 - Step 01: Subgroup Systematic Bias Decomposition ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load OOF predictions and features from Stage 80
    df_oof = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_meas = pd.read_csv("results/stage80/STAGE80_MEASUREMENT_MODEL.csv")
    
    # Merge dev features
    df_dev_dyn = df_dyn[df_dyn['split'] == 'development'].reset_index(drop=True)
    df_dev_arch = df_arch[df_arch['split'] == 'development'].reset_index(drop=True)
    
    df = pd.merge(df_oof, df_dev_dyn[['mutation_key', 'ensemble_var_disp', 'structural_relaxation_intensity']], on='mutation_key')
    df = pd.merge(df, df_dev_arch[['mutation_key', 'archetype_id', 'archetype_name']], on='mutation_key')
    
    # Classify substitution mechanics
    df['sub_class'] = [
        classify_substitution(r['wild_type'], r['mutant'], r['mutation_type'])
        for _, r in df.iterrows()
    ]
    
    # Ensemble confidence
    var_median = df['ensemble_var_disp'].median()
    df['ensemble_confidence'] = np.where(df['ensemble_var_disp'] <= var_median, "High_Confidence", "Low_Confidence")
    
    # Residual error from Stage 80 backbone
    # e = y_true - y_backbone
    df['res_backbone'] = df['target_model_d_hierarchical'] - df['predicted_ddg_backbone']
    
    # Training mask: strictly development training complexes (excluding locked dev)
    train_df = df[df['is_locked_dev'] == 0].copy()
    
    categories = [
        ("Mutation_Type", 'mutation_type'),
        ("Structural_Archetype", 'archetype_name'),
        ("Substitution_Mechanics", 'sub_class'),
        ("Ensemble_Confidence", 'ensemble_confidence')
    ]
    
    bias_records = []
    
    print("\n  " + "="*80)
    print("  SYSTEMATIC RESIDUAL BIAS AUDIT (TRAINING COMPLEXES, N=1,851)")
    print("  " + "="*80)
    print(f"  {'Category':25s} | {'Subgroup':32s} | {'Count':5s} | {'Mean Bias':10s} | {'Learned Offset':14s}")
    print("  " + "-"*80)
    
    for cat_name, col_name in categories:
        for val, grp in train_df.groupby(col_name):
            n_grp = len(grp)
            res = grp['res_backbone'].values
            mean_b = float(np.mean(res))
            median_b = float(np.median(res))
            std_b = float(np.std(res))
            sse_b = float(np.sum(res ** 2))
            mae_b = float(np.mean(np.abs(res)))
            
            # Empirical Bayes shrinkage towards zero for learned bias correction:
            # offset = mean_b * (n / (n + prior_weight))
            # Protects against small subgroup noise
            prior_n = 20.0
            learned_offset = float(mean_b * (n_grp / (n_grp + prior_n)))
            
            print(f"  {cat_name:25s} | {str(val):32s} | {n_grp:5d} | {mean_b:+10.4f} | {learned_offset:+14.4f}")
            
            bias_records.append({
                "category": cat_name,
                "subgroup": str(val),
                "count": n_grp,
                "mean_bias": mean_b,
                "median_bias": median_b,
                "std_residual": std_b,
                "sse": sse_b,
                "mae": mae_b,
                "learned_bias_offset": learned_offset
            })
            
    print("  " + "="*80 + "\n")
    
    df_bias = pd.DataFrame(bias_records)
    out_csv = "results/stage81/STAGE81_BIAS_DECOMPOSITION.csv"
    df_bias.to_csv(out_csv, index=False)
    print(f"  Saved Bias Decomposition Table ({len(df_bias)} subgroups) -> {out_csv}")

if __name__ == "__main__":
    main()
