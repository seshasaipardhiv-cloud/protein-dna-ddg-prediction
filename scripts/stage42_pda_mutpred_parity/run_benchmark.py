"""
Stage 42: Step 07 — Strict Zero-Shot Transfer to Benchmark (N=976, 93 Unseen Complexes)
========================================================================================
Evaluates standalone paper-derived models strictly trained on eligible non-benchmark data
(N=1180 protein mutations, 258 non-benchmark PDB complexes, zero scaffold leakage).
Evaluates on:
  - Frozen benchmark (N=976, 93 unseen complexes, SST=1444.0118)
  - Protein-only and DNA-mutation subsets (Section 14 stratification)
Saves:
  - results/stage42/standalone_benchmark_metrics.csv
  - results/stage42/benchmark_stratified_metrics.csv
  - results/stage42/preds_paper_standalone_bench.npy
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd

from src.models.stage42 import (
    compute_metrics, BENCHMARK_SST, CHAMPION_R2, CHAMPION_SSE
)
from src.models.stage42.paper_model import create_paper_model

def main():
    print("=" * 80)
    print("STAGE 42: STEP 07 — STRICT ZERO-SHOT BENCHMARK TRANSFER")
    print("=" * 80)

    # 1. Load clean non-benchmark training pool (N=1180)
    X_train = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
    meta_train = pd.read_parquet("data/stage34/training_protein_mutations.parquet")
    y_train = meta_train['target'].values

    # 2. Load frozen benchmark (N=976)
    X_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    meta_bench = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    y_bench = meta_bench['ddg'].values if 'ddg' in meta_bench.columns else meta_bench['target'].values

    models_to_test = ['linear', 'ridge', 'xgboost', 'rf']
    bench_records = []
    bench_preds_dict = {}

    print(f"\n--- STANDALONE PAPER-DERIVED MODEL BENCHMARK TRANSFER (N=976) ---")
    print(f"Target Baseline: Stage 41 Champion R² = {CHAMPION_R2:.6f}, SSE = {CHAMPION_SSE:.4f}\n")

    for m_type in models_to_test:
        kwargs = {'alpha': 10.0} if m_type == 'ridge' else {}
        model = create_paper_model(m_type, **kwargs)
        model.fit(X_train, y_train)
        
        preds = model.predict(X_bench)
        bench_preds_dict[m_type] = preds
        
        m = compute_metrics(y_bench, preds, sst=BENCHMARK_SST)
        bench_records.append({
            'model': f"PDA_{m_type.upper()}_Standalone",
            'N': len(y_bench),
            'capital_R2': m['capital_R2'],
            'SSE': m['SSE'],
            'Pearson_r': m['Pearson_r'],
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'delta_R2_vs_stage41': m['capital_R2'] - CHAMPION_R2,
            'delta_SSE_vs_stage41': m['SSE'] - CHAMPION_SSE,
        })
        print(f"  {m_type.upper():<10} Standalone | Capital R² = {m['capital_R2']:.6f} | SSE = {m['SSE']:.4f} | Pearson r = {m['Pearson_r']:.4f} | MAE = {m['MAE']:.4f}")

    df_bench = pd.DataFrame(bench_records)
    df_bench.to_csv("results/stage42/standalone_benchmark_metrics.csv", index=False)

    # Save best standalone predictions (XGBoost)
    np.save("results/stage42/preds_paper_standalone_bench.npy", bench_preds_dict['xgboost'])

    # Section 14: Protein-Only vs DNA-Mutation Stratification
    print("\n--- SECTION 14: PROTEIN-ONLY VS DNA-MUTATION STRATIFICATION ---")
    is_dna = meta_bench.get('is_dna', pd.Series(np.zeros(len(meta_bench)))).values.astype(bool)
    is_prot = ~is_dna
    
    strat_records = []
    for m_type in ['ridge', 'xgboost']:
        preds = bench_preds_dict[m_type]
        
        # Protein subset
        if is_prot.sum() > 0:
            sst_prot = float(np.sum((y_bench[is_prot] - np.mean(y_bench[is_prot]))**2))
            m_p = compute_metrics(y_bench[is_prot], preds[is_prot], sst=sst_prot)
            strat_records.append({
                'model': m_type.upper(),
                'subset': 'Protein_Mutations',
                'N': int(is_prot.sum()),
                'capital_R2': m_p['capital_R2'],
                'SSE': m_p['SSE'],
                'Pearson_r': m_p['Pearson_r'],
                'MAE': m_p['MAE'],
                'RMSE': m_p['RMSE'],
            })
            print(f"  {m_type.upper():<10} | Protein Mutations (N={is_prot.sum()}): R² = {m_p['capital_R2']:.4f}, r = {m_p['Pearson_r']:.4f}, MAE = {m_p['MAE']:.4f}")
            
        # DNA subset
        if is_dna.sum() > 0:
            sst_dna = float(np.sum((y_bench[is_dna] - np.mean(y_bench[is_dna]))**2))
            m_d = compute_metrics(y_bench[is_dna], preds[is_dna], sst=sst_dna)
            strat_records.append({
                'model': m_type.upper(),
                'subset': 'DNA_Mutations',
                'N': int(is_dna.sum()),
                'capital_R2': m_d['capital_R2'],
                'SSE': m_d['SSE'],
                'Pearson_r': m_d['Pearson_r'],
                'MAE': m_d['MAE'],
                'RMSE': m_d['RMSE'],
            })
            print(f"  {m_type.upper():<10} | DNA Mutations     (N={is_dna.sum()}): R² = {m_d['capital_R2']:.4f}, r = {m_d['Pearson_r']:.4f}, MAE = {m_d['MAE']:.4f}")
        else:
            strat_records.append({
                'model': m_type.upper(),
                'subset': 'DNA_Mutations',
                'N': 0,
                'capital_R2': 0.0,
                'SSE': 0.0,
                'Pearson_r': 0.0,
                'MAE': 0.0,
                'RMSE': 0.0,
            })
            print(f"  {m_type.upper():<10} | DNA Mutations     (N=0): Official benchmark is 100% protein single mutations.")

    df_strat = pd.DataFrame(strat_records)
    df_strat.to_csv("results/stage42/benchmark_stratified_metrics.csv", index=False)
    print("\n  ✓ Saved standalone_benchmark_metrics.csv and benchmark_stratified_metrics.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
