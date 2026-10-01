"""
Stage 80 - Script 02: Hierarchical Measurement Model & Source/Assay Effects
Fits source biases, assay offsets, and heteroscedastic uncertainty on training complexes only.
Outputs:
  results/stage80/STAGE80_MEASUREMENT_MODEL.csv
  results/stage80/STAGE80_SOURCE_ASSAY_EFFECTS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def main():
    print("=== Stage 80 - Step 02: Hierarchical Measurement Model ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    # 1. Load Partitioned Observations
    part_file = "results/stage80/STAGE80_DEVELOPMENT_PARTITION.csv"
    df_all = pd.read_csv(part_file)
    
    # Strictly split training observations
    df_train = df_all[df_all['is_locked_dev'] == 0].copy()
    print(f"  Fitting Measurement Model on {len(df_train)} Training Observations ({df_train['complex_id'].nunique()} complexes)...")
    
    # 2. Identify Sources with >= 10 observations in training
    source_counts = df_train['source_id'].value_counts()
    valid_sources = source_counts[source_counts >= 10].index.tolist()
    
    # 3. Fit Source Biases using Overlapping Multi-Source Mutations
    # For mutations measured by multiple sources, estimate b_source relative to consensus
    multi_muts = df_train.groupby('mutation_key').filter(lambda x: x['source_id'].nunique() > 1)
    
    # Center each multi-source mutation around its mean
    mut_means = multi_muts.groupby('mutation_key')['ddg_normalized'].transform('mean')
    multi_muts['centered_dev'] = multi_muts['ddg_normalized'] - mut_means
    
    source_bias_dict = {}
    source_var_dict = {}
    source_records = []
    
    for src in valid_sources:
        src_data = multi_muts[multi_muts['source_id'] == src]
        if len(src_data) >= 5:
            bias = float(src_data['centered_dev'].median())
            var_s = float(np.var(src_data['centered_dev'], ddof=1)) if len(src_data) > 1 else 0.09
        else:
            bias = 0.0
            var_s = 0.09 # Default 0.3 kcal/mol std
            
        source_bias_dict[src] = bias
        source_var_dict[src] = max(0.02, var_s)
        
        # Reliability weight: inverse variance dampened
        rel_weight = float(1.0 / np.sqrt(source_var_dict[src]))
        
        source_records.append({
            "source_id": src,
            "n_observations": int(len(df_train[df_train['source_id'] == src])),
            "n_multi_source_replicates": int(len(src_data)),
            "mean_bias": float(bias),
            "residual_variance": float(source_var_dict[src]),
            "residual_std": float(np.sqrt(source_var_dict[src])),
            "assay_reliability_weight": float(rel_weight)
        })
        
    df_sources = pd.DataFrame(source_records).sort_values('n_observations', ascending=False)
    out_sources = "results/stage80/STAGE80_SOURCE_ASSAY_EFFECTS.csv"
    df_sources.to_csv(out_sources, index=False)
    print(f"  Saved Source/Assay Effects ({len(df_sources)} sources) -> {out_sources}")
    print(f"    Source Bias Highlights:\n{df_sources[['source_id', 'mean_bias', 'residual_std', 'assay_reliability_weight']].head(6)}")
    
    # 4. Apply Measurement Model to All Observations
    # y_debiased = y_raw - b_source
    measurement_rows = []
    
    # Compute within-mutation empirical variance & source dispersion
    mut_dispersion = df_all.groupby('mutation_key').agg(
        emp_var=('ddg_normalized', lambda x: float(np.var(x, ddof=1)) if len(x) > 1 else 0.0),
        src_disp=('ddg_normalized', lambda x: float(np.ptp(x)) if len(x) > 1 else 0.0),
        n_obs=('ddg_normalized', 'count')
    ).to_dict(orient='index')
    
    for idx, r in df_all.iterrows():
        k = r['mutation_key']
        src = r['source_id']
        y_raw = float(r['ddg_normalized'])
        
        # Source bias correction (learned from training pool only)
        b_src = source_bias_dict.get(src, 0.0)
        y_debiased = y_raw - b_src
        
        disp_info = mut_dispersion.get(k, {'emp_var': 0.0, 'src_disp': 0.0, 'n_obs': 1})
        emp_v = disp_info['emp_var']
        s_disp = disp_info['src_disp']
        n_obs = disp_info['n_obs']
        
        # Measurement confidence: higher when replicated with low variance
        within_std = np.sqrt(emp_v)
        conf = float(1.0 / (1.0 + within_std))
        
        # Observation weight: balances replicate precision without letting replicated mutations dominate
        # weight = sqrt(N_obs) / (1 + std) clipped to [0.5, 2.0]
        obs_w = float(np.clip(np.sqrt(n_obs) / (1.0 + within_std), 0.5, 2.0))
        
        measurement_rows.append({
            "observation_id": r['observation_id'],
            "mutation_key": k,
            "complex_id": r['complex_id'],
            "pdb_id": r['pdb_id'],
            "chain_id": r['chain_id'],
            "wt_entity": r['wt_entity'],
            "pos": r['pos'],
            "mut_entity": r['mut_entity'],
            "mutation_type": r['mutation_type'],
            "source_id": src,
            "publication_id": r['publication_id'],
            "raw_ddg": y_raw,
            "source_bias_correction": b_src,
            "source_debiased_ddg": y_debiased,
            "empirical_variance": emp_v,
            "source_dispersion": s_disp,
            "measurement_confidence": conf,
            "observation_weight": obs_w,
            "is_locked_dev": r['is_locked_dev']
        })
        
    df_meas = pd.DataFrame(measurement_rows)
    out_meas = "results/stage80/STAGE80_MEASUREMENT_MODEL.csv"
    df_meas.to_csv(out_meas, index=False)
    print(f"  Saved Full Measurement Model ({len(df_meas)} observations) -> {out_meas}")

if __name__ == "__main__":
    main()
