"""
Stage 28 REF — Step 05: Run Official Benchmark Evaluation
==========================================================
Evaluates Stage 28 predictions on the frozen benchmark:
    N=976, SST=1444.0118, 93 unseen complexes

Applies Stage28SafetyGate:
    PROMOTE if SSE < 1071.5328 AND R² > 0.257947
    otherwise: KEEP STAGE26 CHAMPION

Outputs:
    results/stage28_ref/STAGE28_RESULT.txt
    results/stage28_ref/STAGE28_PREDICTIONS.csv
    results/stage28_ref/STAGE28_ABLATION_MATRIX.md

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28 import (
    Stage28SafetyGate,
    compute_metrics,
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration,
)

SST = 1444.0118


def run_benchmark():
    print("=" * 80)
    print("STAGE 28 REF - STEP 05: RUN OFFICIAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    os.makedirs("results/stage28_ref", exist_ok=True)

    # ── Load predictions ──────────────────────────────────────────────────────
    pred_data = np.load("data/stage28_ref/final_predictions.npz")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = pred_data['y_true'].astype(np.float64)
    y_s26 = pred_data['y_s26'].astype(np.float64)
    y_cand = pred_data['y_cand_raw'].astype(np.float64)

    # ── Safety Gate ───────────────────────────────────────────────────────────
    gate = Stage28SafetyGate()
    result = gate.evaluate(y_true, y_cand, y_s26)

    m_s26 = result['working_champion']
    m_cand = result['candidate_raw']
    verdict = result['verdict']
    is_promoted = result['is_promoted']

    print(f"\nBenchmark Results (N={len(y_true)}, SST={SST:.4f}, Complexes=93):")
    print(f"  Stage 26 Champion : R²={m_s26['r2']:.6f}, SSE={m_s26['sse']:.4f}, "
          f"r={m_s26['r']:.4f}, MAE={m_s26['mae']:.4f}, RMSE={m_s26['rmse']:.4f}")
    print(f"  Stage 28 Candidate: R²={m_cand['r2']:.6f}, SSE={m_cand['sse']:.4f}, "
          f"r={m_cand['r']:.4f}, MAE={m_cand['mae']:.4f}, RMSE={m_cand['rmse']:.4f}")
    print(f"  ΔR²={m_cand['delta_r2']:+.6f}, ΔSSE={m_cand['delta_sse']:+.4f}")
    print(f"\n  Verdict: {verdict}")

    # ── Write STAGE28_RESULT.txt ──────────────────────────────────────────────
    res_text = f"""================================================================================
STAGE 28 REF - RECOGNITION ENERGY FIELD + MUTATION-TO-RECOGNITION CODE
================================================================================
Frozen Benchmark (N=976, SST=1444.0118, Unseen Complexes=93):

Stage 26 Champion : R² = {m_s26['r2']:.6f}, SSE = {m_s26['sse']:.4f}, r = {m_s26['r']:.4f}, MAE = {m_s26['mae']:.4f}, RMSE = {m_s26['rmse']:.4f}
Stage 28 Candidate: R² = {m_cand['r2']:.6f}, SSE = {m_cand['sse']:.4f}, r = {m_cand['r']:.4f}, MAE = {m_cand['mae']:.4f}, RMSE = {m_cand['rmse']:.4f}
Delta (S28 - S26) : ΔR² = {m_cand['delta_r2']:+.6f}, ΔSSE = {m_cand['delta_sse']:+.4f}

Promotion Condition: R² > 0.257947 AND SSE < 1071.5328
Promotion Status   : {'PROMOTED' if is_promoted else 'REJECTED (DELIVERY GATED)'}

VERDICT:
{verdict}
================================================================================
"""
    with open("results/stage28_ref/STAGE28_RESULT.txt", "w") as f:
        f.write(res_text)

    # ── Save STAGE28_PREDICTIONS.csv ──────────────────────────────────────────
    df_preds = pd.DataFrame({
        'pdb_id': df_bench['pdb_id'],
        'mutation_type': df_bench['mutation_type'],
        'wt_entity': df_bench['wt_entity'],
        'pos': df_bench['pos'],
        'mut_entity': df_bench['mut_entity'],
        'y_true': y_true,
        'y_stage26': y_s26,
        'y_stage28_raw': pred_data['y_s28_raw'],
        'y_cand': y_cand,
        'delta_base': pred_data['delta_base_mean'],
        'delta_shape': pred_data['delta_shape_mean'],
        'delta_context': pred_data['delta_ctx_mean'],
        'uncertainty': pred_data['uncertainty_mean'],
        'y_delivered': result['delivery']['predictions'],
    })
    df_preds.to_csv("results/stage28_ref/STAGE28_PREDICTIONS.csv", index=False)

    # ── Build Ablation Matrix ──────────────────────────────────────────────────
    ABLATION_NAMES = {
        'pred_01': 'Stage 26 champion (baseline)',
        'pred_02': 'Recognition matrix only (no bias)',
        'pred_03': 'No protein branch',
        'pred_04': 'No DNA branch',
        'pred_05': 'No base readout',
        'pred_06': 'No shape readout',
        'pred_07': 'No context field',
        'pred_08': 'No profile retrieval (N/A)',
        'pred_09': 'No external pretraining (N/A)',
        'pred_10': 'No field difference (MUT field only)',
        'pred_11': 'No uncertainty (fixed variance)',
        'pred_12': 'No epistasis (N/A)',
        'pred_13': 'Random protein-DNA pairing',
        'pred_14': 'Shuffled DNA positions',
        'pred_15': 'Shuffled protein positions',
        'pred_16': 'Random recognition profiles',
        'pred_17': 'WT/MUT labels swapped',
        'pred_18': 'Random shape features',
        'pred_19': 'Random recognition matrix',
        'pred_20': 'Full Stage 28 (final candidate)',
    }

    ablation_rows = []
    for key, desc in ABLATION_NAMES.items():
        if key not in pred_data:
            continue
        p = pred_data[key].astype(np.float64)
        m = compute_metrics(y_true, p, sst=SST)
        ablation_rows.append({
            'control_id': key,
            'description': desc,
            'r2': m['r2'],
            'sse': m['sse'],
            'r': m['r'],
            'mae': m['mae'],
            'rmse': m['rmse'],
        })

    df_abl = pd.DataFrame(ablation_rows)
    md_abl = f"""# STAGE 28 REF — ABLATION MATRIX
**Architecture**: Recognition Energy Field (base + shape + context bilinear)

Evaluated on Frozen Benchmark ($N=976$, $\\mathrm{{SST}}=1444.0118$, 93 unseen complexes).

| ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for _, row in df_abl.iterrows():
        md_abl += f"| `{row['control_id']}` | {row['description']} | {row['r2']:.6f} | {row['sse']:.4f} | {row['r']:.4f} | {row['mae']:.4f} | {row['rmse']:.4f} |\n"

    md_abl += f"""
### Verdict
- **Stage 26 Champion (Baseline)**: $R^2 = {m_s26['r2']:.6f}$, $\\mathrm{{SSE}} = {m_s26['sse']:.4f}$
- **Stage 28 Candidate**: $R^2 = {m_cand['r2']:.6f}$, $\\mathrm{{SSE}} = {m_cand['sse']:.4f}$
- **Safety Gate Verdict**: `{verdict}`
"""
    with open("results/stage28_ref/STAGE28_ABLATION_MATRIX.md", "w") as f:
        f.write(md_abl)

    print(f"\n  Exported STAGE28_RESULT.txt, STAGE28_PREDICTIONS.csv, STAGE28_ABLATION_MATRIX.md")
    print("Step 05 complete.")
    print("=" * 80)


if __name__ == '__main__':
    run_benchmark()
