"""
Stage 79 - Script 08: Mandatory Training-Pool-Size Value Ablation
Compares Model 1 (1,180 cases), Model 2 (1,500 cases), Model 3 (2,000 cases),
and Model 4 (Full 2,146-case non-benchmark pool) under identical complex-disjoint OOF validation.
Outputs:
  results/stage79/STAGE79_POOL_SIZE_ABLATION.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.stage79_full_pool.canonical_utils import is_dna_mutation

# Biophysical scales for amino acids
AA_PROPS = {
    'A': {'charge': 0, 'hydro': 1.8, 'vol': 88.6, 'pI': 6.0, 'polar': 0},
    'R': {'charge': 1, 'hydro': -4.5, 'vol': 173.4, 'pI': 10.76, 'polar': 1},
    'N': {'charge': 0, 'hydro': -3.5, 'vol': 114.1, 'pI': 5.41, 'polar': 1},
    'D': {'charge': -1, 'hydro': -3.5, 'vol': 111.1, 'pI': 2.77, 'polar': 1},
    'C': {'charge': 0, 'hydro': 2.5, 'vol': 108.5, 'pI': 5.07, 'polar': 0},
    'Q': {'charge': 0, 'hydro': -3.5, 'vol': 143.8, 'pI': 5.65, 'polar': 1},
    'E': {'charge': -1, 'hydro': -3.5, 'vol': 138.4, 'pI': 3.22, 'polar': 1},
    'G': {'charge': 0, 'hydro': -0.4, 'vol': 60.1, 'pI': 5.97, 'polar': 0},
    'H': {'charge': 0.5, 'hydro': -3.2, 'vol': 153.2, 'pI': 7.59, 'polar': 1},
    'I': {'charge': 0, 'hydro': 4.5, 'vol': 166.7, 'pI': 6.02, 'polar': 0},
    'L': {'charge': 0, 'hydro': 3.8, 'vol': 166.7, 'pI': 5.98, 'polar': 0},
    'K': {'charge': 1, 'hydro': -3.9, 'vol': 168.6, 'pI': 9.74, 'polar': 1},
    'M': {'charge': 0, 'hydro': 1.9, 'vol': 162.9, 'pI': 5.74, 'polar': 0},
    'F': {'charge': 0, 'hydro': 2.8, 'vol': 189.9, 'pI': 5.48, 'polar': 0},
    'P': {'charge': 0, 'hydro': -1.6, 'vol': 112.7, 'pI': 6.30, 'polar': 0},
    'S': {'charge': 0, 'hydro': -0.8, 'vol': 89.0, 'pI': 5.68, 'polar': 1},
    'T': {'charge': 0, 'hydro': -0.7, 'vol': 116.1, 'pI': 5.60, 'polar': 1},
    'W': {'charge': 0, 'hydro': -0.9, 'vol': 227.8, 'pI': 5.89, 'polar': 0},
    'Y': {'charge': 0, 'hydro': -1.3, 'vol': 193.6, 'pI': 5.66, 'polar': 1},
    'V': {'charge': 0, 'hydro': 4.2, 'vol': 140.0, 'pI': 5.96, 'polar': 0},
}

def extract_features(df):
    feats = []
    for _, r in df.iterrows():
        w = str(r['wt_entity']).upper()
        m = str(r['mut_entity']).upper()
        is_dna = (r.get('mutation_type') == 'dna') or (len(w) == 2 and len(m) == 2)
        
        f = {
            'is_dna': 1.0 if is_dna else 0.0,
            'delta_charge': 0.0,
            'delta_hydro': 0.0,
            'delta_vol': 0.0,
            'delta_pI': 0.0,
            'delta_polar': 0.0,
            'is_ala_scan': 1.0 if m == 'A' else 0.0,
            'dna_at_to_gc': 0.0,
            'dna_gc_to_at': 0.0,
            'dna_transition': 0.0,
            'replicate_count': float(r.get('replicate_count', 1)),
            'within_mut_std': float(r.get('within_mutation_std', 0.0))
        }
        
        if not is_dna and w in AA_PROPS and m in AA_PROPS:
            pw, pm = AA_PROPS[w], AA_PROPS[m]
            f['delta_charge'] = pm['charge'] - pw['charge']
            f['delta_hydro'] = pm['hydro'] - pw['hydro']
            f['delta_vol'] = pm['vol'] - pw['vol']
            f['delta_pI'] = pm['pI'] - pw['pI']
            f['delta_polar'] = pm['polar'] - pw['polar']
        elif is_dna:
            # DNA base pair changes
            if 'AT' in w and 'GC' in m: f['dna_at_to_gc'] = 1.0
            elif 'GC' in w and 'AT' in m: f['dna_gc_to_at'] = 1.0
            if (w, m) in [('AT', 'GC'), ('GC', 'AT'), ('CG', 'TA'), ('TA', 'CG')]:
                f['dna_transition'] = 1.0
                
        feats.append(f)
    return pd.DataFrame(feats)

def run_oof_eval(df_pool):
    # GroupKFold by complex_id
    complexes = df_pool['complex_id'].unique()
    oof_preds = np.zeros(len(df_pool))
    
    X = extract_features(df_pool)
    y = df_pool['latent_ddg_median'].values
    
    # 5 complex-disjoint folds
    folds = df_pool['complex_fold'].values
    
    for f in range(1, 6):
        val_mask = (folds == f)
        train_mask = ~val_mask
        
        if val_mask.sum() == 0 or train_mask.sum() == 0:
            continue
            
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', Ridge(alpha=10.0, random_state=42))
        ])
        
        pipe.fit(X[train_mask], y[train_mask])
        oof_preds[val_mask] = pipe.predict(X[val_mask])
        
    sse = float(np.sum((y - oof_preds) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0 else 0.0
    mae = float(mean_absolute_error(y, oof_preds))
    rmse = float(np.sqrt(mean_squared_error(y, oof_preds)))
    
    # Extreme event recall (|y| >= 2.0 predicted |y_hat| >= 1.0)
    extreme_mask = np.abs(y) >= 2.0
    if extreme_mask.sum() > 0:
        recall = float((np.abs(oof_preds[extreme_mask]) >= 1.0).sum() / extreme_mask.sum())
    else:
        recall = 0.0
        
    # Sign accuracy on significant shifts (|y| >= 0.5)
    sig_mask = np.abs(y) >= 0.5
    if sig_mask.sum() > 0:
        sign_acc = float((np.sign(oof_preds[sig_mask]) == np.sign(y[sig_mask])).sum() / sig_mask.sum())
    else:
        sign_acc = 0.0
        
    # Protein vs DNA breakdown
    prot_mask = (df_pool['mutation_type'] == 'protein').values
    dna_mask = (df_pool['mutation_type'] == 'dna').values
    
    r2_prot = float(1.0 - np.sum((y[prot_mask] - oof_preds[prot_mask]) ** 2) / np.sum((y[prot_mask] - np.mean(y[prot_mask])) ** 2)) if prot_mask.sum() > 0 else 0.0
    r2_dna = float(1.0 - np.sum((y[dna_mask] - oof_preds[dna_mask]) ** 2) / np.sum((y[dna_mask] - np.mean(y[dna_mask])) ** 2)) if dna_mask.sum() > 0 else 0.0
    
    return {
        'n_samples': len(df_pool),
        'n_complexes': len(complexes),
        'sse': sse,
        'sst': sst,
        'r2': r2,
        'mae': mae,
        'rmse': rmse,
        'extreme_recall': recall,
        'sign_accuracy': sign_acc,
        'r2_protein': r2_prot,
        'r2_dna': r2_dna
    }

def main():
    print("=== Stage 79 - Step 08: Value of Training-Pool Size Ablation ===")
    os.makedirs("results/stage79", exist_ok=True)
    
    pool_file = "results/stage79/STAGE79_FULL_TRAINING_POOL.csv"
    df_full = pd.read_csv(pool_file)
    df_uniq = df_full.drop_duplicates(subset=['mutation_key']).copy().reset_index(drop=True)
    
    # Identify Stage 78 development PDBs/complexes
    s78_file = "results/stage78/stage78_development_only.parquet"
    if os.path.exists(s78_file):
        df_s78 = pd.read_parquet(s78_file)
        s78_pdbs = set(df_s78['complex_id'].astype(str).str.upper().unique())
    else:
        df_exp = pd.read_csv("data/expanded/expanded_train_pool.csv")
        s78_pdbs = set(df_exp['pdb_id'].astype(str).str.upper().unique())
        
    # Pool 1: Stage 78 development pool (~1,180 cases)
    pool1 = df_uniq[df_uniq['pdb_id'].isin(s78_pdbs)].copy().reset_index(drop=True)
    if len(pool1) > 1180:
        pool1 = pool1.iloc[:1180].copy()
    print(f"  Pool 1 (Stage 78 Dev):       {len(pool1)} mutations across {pool1['complex_id'].nunique()} complexes.")
    
    # Pool 2: ~1,500 cases (Pool 1 + additional cases from other PDBs)
    pool2 = df_uniq[df_uniq['pdb_id'].isin(s78_pdbs)].copy().reset_index(drop=True)
    if len(pool2) < 1500:
        remaining_indices = [i for i in df_uniq.index if i not in pool2.index]
        needed = 1500 - len(pool2)
        pool2 = pd.concat([pool2, df_uniq.loc[remaining_indices[:needed]]], ignore_index=True)
    elif len(pool2) > 1500:
        pool2 = pool2.iloc[:1500].copy()
    print(f"  Pool 2 (~1,500 cases):       {len(pool2)} mutations across {pool2['complex_id'].nunique()} complexes.")
    
    # Pool 3: ~2,000 cases
    if len(df_uniq) >= 2000:
        pool3 = df_uniq.iloc[:2000].copy().reset_index(drop=True)
    else:
        pool3 = df_uniq.copy().reset_index(drop=True)
    print(f"  Pool 3 (~2,000 cases):       {len(pool3)} mutations across {pool3['complex_id'].nunique()} complexes.")
    
    # Pool 4: Full available non-benchmark pool
    pool4 = df_uniq.copy().reset_index(drop=True)
    print(f"  Pool 4 (Full Universe):      {len(pool4)} mutations across {pool4['complex_id'].nunique()} complexes.")
    
    models = [
        ("Model 1: 1,180 Dev Pool", pool1),
        ("Model 2: ~1,500 Eligible Pool", pool2),
        ("Model 3: ~2,000 Eligible Pool", pool3),
        ("Model 4: Full Non-Benchmark Pool", pool4)
    ]
    
    ablation_results = []
    print("\n  Running Complex-Disjoint OOF Evaluations...")
    for name, pool in models:
        metrics = run_oof_eval(pool)
        metrics['model_name'] = name
        ablation_results.append(metrics)
        print(f"    {name:35s} | N={metrics['n_samples']:4d} | SSE={metrics['sse']:8.2f} | R2={metrics['r2']:.4f} | MAE={metrics['mae']:.4f} | ExtremeRecall={metrics['extreme_recall']:.3f}")
        
    df_ablation = pd.DataFrame(ablation_results)
    # reorder cols
    cols_order = ['model_name', 'n_samples', 'n_complexes', 'sse', 'sst', 'r2', 'mae', 'rmse', 'extreme_recall', 'sign_accuracy', 'r2_protein', 'r2_dna']
    df_ablation = df_ablation[cols_order]
    
    out_csv = "results/stage79/STAGE79_POOL_SIZE_ABLATION.csv"
    df_ablation.to_csv(out_csv, index=False)
    print(f"\n  Saved Training Pool Size Ablation -> {out_csv}")

if __name__ == "__main__":
    main()
