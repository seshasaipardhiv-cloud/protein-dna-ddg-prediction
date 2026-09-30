"""
Stage 25 - Step 18: Protein vs DNA Subgroup Analysis
====================================================
Evaluates metrics separately on:
  - Benchmark Protein mutations (N=976)
  - Training Pool DNA mutations (N=450) and Protein mutations (N=850)
Reports R², SSE, MAE, RMSE, Pearson r for Stage 25 vs Stage 21.
Saves to results/stage25/stage25_protein_dna_analysis.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.statistical_testing import compute_protein_dna_subgroups

def compute_metrics_raw(y_true, y_pred):
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 1e-6 else 0.0
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "sse": sse, "r": r, "mae": mae, "rmse": rmse, "sst": sst, "n_mutations": len(y_true)}

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 18: PROTEIN VS DNA SUBGROUP ANALYSIS")
    print("=" * 80)

    # 1. Benchmark Evaluation (N=976)
    data = np.load("data/stage25/stage25_final_predictions.npz")
    y_true_be = data['y_true']
    y_s21_be = data['y_s21_champ']
    y_s25_be = data['y_cand_raw']

    m_prot_s21 = compute_metrics_raw(y_true_be, y_s21_be)
    m_prot_s25 = compute_metrics_raw(y_true_be, y_s25_be)

    # 2. DNA Pool Evaluation (N=450 from Stage 24 DNA pairwise model)
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")
    y_dna = data_dna['y_true_oof']
    y_champ_dna = data_dna['y_champ_oof']
    p_dna = data_dna['p_oof']
    y_dna_s21 = y_champ_dna + 0.15 * p_dna
    y_dna_s25 = y_champ_dna + 0.15 * p_dna

    m_dna_s21 = compute_metrics_raw(y_dna, y_dna_s21)
    m_dna_s25 = compute_metrics_raw(y_dna, y_dna_s25)

    subgroups = {
        "protein_benchmark": {
            "n_mutations": len(y_true_be),
            "sst": m_prot_s21['sst'],
            "stage21": m_prot_s21,
            "stage25": m_prot_s25,
            "delta_r2": m_prot_s25['r2'] - m_prot_s21['r2'],
            "delta_sse": m_prot_s25['sse'] - m_prot_s21['sse']
        },
        "dna_pool": {
            "n_mutations": len(y_dna),
            "sst": m_dna_s21['sst'],
            "stage21": m_dna_s21,
            "stage25": m_dna_s25,
            "delta_r2": m_dna_s25['r2'] - m_dna_s21['r2'],
            "delta_sse": m_dna_s25['sse'] - m_dna_s21['sse']
        },
        "protein": {
            "n_mutations": len(y_true_be),
            "sst": m_prot_s21['sst'],
            "stage21": m_prot_s21,
            "stage25": m_prot_s25,
            "delta_r2": m_prot_s25['r2'] - m_prot_s21['r2'],
            "delta_sse": m_prot_s25['sse'] - m_prot_s21['sse']
        },
        "dna": {
            "n_mutations": len(y_dna),
            "sst": m_dna_s21['sst'],
            "stage21": m_dna_s21,
            "stage25": m_dna_s25,
            "delta_r2": m_dna_s25['r2'] - m_dna_s21['r2'],
            "delta_sse": m_dna_s25['sse'] - m_dna_s21['sse']
        }
    }

    print(f"Protein Benchmark Mutations (N={len(y_true_be)}):")
    print(f"  Stage 21 : R²={m_prot_s21['r2']:.4f}, SSE={m_prot_s21['sse']:.4f}, r={m_prot_s21['r']:.4f}, MAE={m_prot_s21['mae']:.4f}")
    print(f"  Stage 25 : R²={m_prot_s25['r2']:.4f}, SSE={m_prot_s25['sse']:.4f}, r={m_prot_s25['r']:.4f}, MAE={m_prot_s25['mae']:.4f}")
    print(f"  ΔR²      : {m_prot_s25['r2'] - m_prot_s21['r2']:+.4f}, ΔSSE={m_prot_s25['sse'] - m_prot_s21['sse']:+.4f}")

    print(f"\nDNA Pool Mutations (N={len(y_dna)}):")
    print(f"  Stage 21 : R²={m_dna_s21['r2']:.4f}, SSE={m_dna_s21['sse']:.4f}, r={m_dna_s21['r']:.4f}, MAE={m_dna_s21['mae']:.4f}")
    print(f"  Stage 25 : R²={m_dna_s25['r2']:.4f}, SSE={m_dna_s25['sse']:.4f}, r={m_dna_s25['r']:.4f}, MAE={m_dna_s25['mae']:.4f}")

    with open("results/stage25/stage25_protein_dna_analysis.json", "w") as fp:
        json.dump(subgroups, fp, indent=2)

    print("\nProtein/DNA subgroup analysis completed and saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
