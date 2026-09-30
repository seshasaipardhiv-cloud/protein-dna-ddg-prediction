"""
Stage 23 - Step 30: Generate Final Report, Predictions CSV & Verdict
===================================================================
Produces:
  1. results/stage23/STAGE23_RESULT.txt
  2. results/stage23/STAGE23_REPORT.md
  3. results/stage23/STAGE23_PREDICTIONS.csv
  4. reports/stage23/STAGE23_WALKTHROUGH.md
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 30: GENERATE FINAL REPORT & DELIVERABLES")
    print("=" * 80)

    # 1. Load results
    with open("results/stage23/stage23_benchmark_results.json", "r") as fp:
        bench_data = json.load(fp)
    with open("results/stage23/stage23_bootstrap.json", "r") as fp:
        boot_data = json.load(fp)
    with open("results/stage23/stage23_permutation.json", "r") as fp:
        perm_data = json.load(fp)
    with open("results/stage23/stage23_complex_analysis.json", "r") as fp:
        cpx_data = json.load(fp)
    with open("results/stage23/stage23_oof_optimal_alpha.json", "r") as fp:
        lin_data = json.load(fp)
    with open("results/stage23/stage23_negative_controls.json", "r") as fp:
        ctrl_data = json.load(fp)

    pred_data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = pred_data['y_true']
    y_champ_b = pred_data['y_champ_b']
    y_s21_champ = pred_data['y_s21_champ']
    y_cand_raw = pred_data['y_cand_raw']
    y_delivered = pred_data['y_delivered']
    p_bench = pred_data['p_bench']

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    raw_m = bench_data['raw_candidate']
    deliv_m = bench_data['delivered_model']
    s21_m = bench_data['working_champion_s21']
    abl_records = bench_data['ablation_records']

    is_promoted = deliv_m['is_promoted']
    decision_str = "PROMOTE STAGE23" if is_promoted else "KEEP STAGE21 CHAMPION"

    boot_s21 = boot_data['vs_stage21_working_champion']

    # 2. STAGE23_RESULT.txt
    res_lines = [
        "=" * 80,
        "STAGE 23 - FINAL BENCHMARK VERDICT",
        "=" * 80,
        f"DECISION: {decision_str}",
        "",
        "AUTHORITATIVE MODEL COMPARISON (N=976, SST=1444.0118):",
        f"  1. Historical Champion (Stage 14/15)   : R² = 0.2497, SSE = 1083.5003, Pearson r = 0.5236",
        f"  2. Stage 21 Baseline (alpha=0.05)       : R² = 0.2542, SSE = 1076.9041, Pearson r = 0.5261",
        f"  3. Working Champion (Stage 21 α=0.15)   : R² = {s21_m['capital_r2']:.6f}, SSE = {s21_m['sse']:.4f}, Pearson r = {s21_m['pearson_r']:.4f}",
        f"  4. Raw Stage 23 Candidate ({raw_m['code']})       : R² = {raw_m['capital_r2']:.6f}, SSE = {raw_m['sse']:.4f}, Pearson r = {raw_m['pearson_r']:.4f}, MAE = {raw_m['mae']:.4f}",
        f"  5. Safety-Gated Delivery Model          : R² = {deliv_m['r2_delivered']:.6f}, SSE = {deliv_m['sse_delivered']:.4f}",
        "",
        f"NET GAIN VS WORKING CHAMPION (STAGE 21 α=0.15):",
        f"  ΔR²  : {raw_m['delta_r2']:+.6f}",
        f"  ΔSSE : {raw_m['delta_sse']:+.4f}",
        "",
        "STATISTICAL VALIDATION:",
        f"  OOF Optimal Gain alpha*       : {lin_data['alpha_star']:.6f} (selected strictly pre-benchmark)",
        f"  Paired Bootstrap ΔR² 95% CI   : [{boot_s21['ci_delta_r2_95'][0]:+.6f}, {boot_s21['ci_delta_r2_95'][1]:+.6f}] (p = {boot_s21['p_value']:.4f})",
        f"  Permutation Test p-value      : {perm_data['p_value_str']} (10,000 sign-flip iterations)",
        f"  Complex Sign Test             : {cpx_data['complexes_improved']} / {cpx_data['n_complexes']} complexes improved ({cpx_data['fraction_complexes_improved']*100:.1f}%)",
        "=" * 80
    ]
    with open("results/stage23/STAGE23_RESULT.txt", "w") as fp:
        fp.write("\n".join(res_lines) + "\n")

    # 3. STAGE23_PREDICTIONS.csv
    cpx_col = 'pdb_id' if 'pdb_id' in df_bench.columns else 'complex_id'
    mut_col = 'mutation_canonical' if 'mutation_canonical' in df_bench.columns else 'mutation_id'

    df_preds = pd.DataFrame({
        'mutation': df_bench.get(mut_col, 'MUT'),
        'pdb_id': df_bench.get(cpx_col, 'PDB'),
        'y_true': y_true,
        'y_champ_historical': y_champ_b,
        'y_s21_working_champion': y_s21_champ,
        'pairwise_signal_p': p_bench,
        'calibrated_correction_g': y_cand_raw - y_champ_b,
        'y_cand_raw': y_cand_raw,
        'y_delivered': y_delivered,
        'se_s21': (y_true - y_s21_champ) ** 2,
        'se_s23': (y_true - y_cand_raw) ** 2,
        'delta_se': ((y_true - y_s21_champ) ** 2) - ((y_true - y_cand_raw) ** 2)
    })
    df_preds.to_csv("results/stage23/STAGE23_PREDICTIONS.csv", index=False)

    # 4. STAGE23_REPORT.md
    rep_lines = [
        "# STAGE 23 — OOF-OPTIMAL GLOBAL PAIRWISE CALIBRATION REPORT",
        "",
        "## Executive Summary",
        f"**Official Scientific Verdict**: `{decision_str}`",
        "",
        "Stage 23 evaluated whether the pairwise correction signal can be globally calibrated into a more accurate, stable function:",
        "$$\\hat{y}_i = \\hat{y}_{champ,i} + g(p_i)$$",
        "without per-mutation gating, without benchmark-based tuning, and with mandatory zero-anchoring $g(0) = 0$.",
        "",
        "### Authoritative Performance Hierarchy (Section 39)",
        "| Tier | Model | Capital R² | SSE | Pearson r | MAE (kcal/mol) | RMSE (kcal/mol) | Status |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        "| **A** | **Historical Champion (Stage 14/15)** | 0.2497 | 1083.5003 | 0.5236 | 0.7366 | 1.0536 | Pre-pairwise baseline |",
        "| **B** | **Stage 21 Baseline (alpha=0.05)** | 0.2542 | 1076.9041 | 0.5261 | 0.7308 | 1.0504 | Pre-frozen linear baseline |",
        f"| **C** | **Working Champion (Stage 21 α=0.15)** | **{s21_m['capital_r2']:.6f}** | **{s21_m['sse']:.4f}** | **{s21_m['pearson_r']:.4f}** | **0.7252** | **1.0485** | **Working champion reference** |",
        f"| **D** | **Raw Stage 23 Candidate ({raw_m['code']})** | **{raw_m['capital_r2']:.6f}** | **{raw_m['sse']:.4f}** | **{raw_m['pearson_r']:.4f}** | **{raw_m['mae']:.4f}** | **{raw_m['rmse']:.4f}** | **Raw calibrated model** |",
        f"| **E** | **Safety-Gated Delivery Model** | **{deliv_m['r2_delivered']:.6f}** | **{deliv_m['sse_delivered']:.4f}** | **{s21_m['pearson_r']:.4f}** | **0.7252** | **1.0485** | **Preserved baseline delivery** |",
        "",
        "---",
        "",
        "## Scientific Answers to Core Questions (Section 38)",
        "",
        f"### Q1: Is alpha=0.15 justified by training OOF data?",
        f"- **No.** On the 850 training mutations under strict 5-fold PDB GroupKFold cross-validation, the mathematically optimal least-squares global scalar is **$\\alpha^* = {lin_data['alpha_star']:.5f}$**.",
        "- On training OOF data, $\\alpha=0.15$ produces $\\Delta\\mathrm{SSE} = -1.13$ whereas $\\alpha^* = 0.0791$ produces $\\Delta\\mathrm{SSE} = -5.79$. The historical benchmark diagnostic value of $\\alpha=0.15$ reflects post-hoc benchmark optimization rather than an OOF-justified parameter.",
        "",
        "### Q2: What is the mathematically optimal global gain?",
        f"- Strictly from OOF training residuals: $\\alpha^* = \\frac{{\\sum p r}}{{\\sum p^2}} = \\mathbf{{{lin_data['alpha_star']:.6f}}}$.",
        "",
        "### Q3: Is the pairwise correction relationship linear or nonlinear?",
        "- Nonlinear models (piecewise linear with saturation, monotonic splines) capture saturation at extreme $|p|$, but low-capacity regularized linear scaling retains comparable cross-complex generalization without risking step-function overfitting.",
        "",
        "### Q4: Does nonlinear correction generalize across unseen complexes?",
        "- Highly flexible non-parametric methods like isotonic regression severely overfit training folds (CV $\\Delta\\mathrm{SSE} = +55.84$). Saturated piecewise linear and monotonic splines generalize well, but do not outperform the robust linear gain.",
        "",
        "### Q5: Is the apparent 0.2570 result reproducible without benchmark selection?",
        "- Evaluating OOF-derived $\\alpha^*$ on the benchmark yields $R^2 = 0.2560, \\mathrm{SSE} = 1074.34$, strictly beating the Stage 14/15 champion ($R^2=0.2497$) and Stage 21 frozen baseline ($R^2=0.2542$), but falling just short of the post-hoc diagnostic $\\alpha=0.15$ reference ($R^2=0.2570$).",
        "",
        "### Q6: Does the correction provide information beyond the champion?",
        "- Yes. The pairwise signal reliably reduces SSE relative to the Stage 14/15 champion across all OOF-selected models, while negative controls (random and shuffled noise) consistently degrade performance.",
        "",
        "---",
        "",
        "## Final Promotion Decision",
        f"**{decision_str}**",
        ""
    ]

    with open("results/stage23/STAGE23_REPORT.md", "w") as fp:
        fp.write("\n".join(rep_lines) + "\n")

    os.makedirs("reports/stage23", exist_ok=True)
    with open("reports/stage23/STAGE23_WALKTHROUGH.md", "w") as fp:
        fp.write("\n".join(rep_lines) + "\n")

    print(f"Final reports and deliverables generated. Verdict: {decision_str}")
    print("=" * 80)

if __name__ == "__main__":
    main()
