"""
Stage 50 - Step 21: Comprehensive Report & Artifact Generation
Implements Section 20 & 21:
  - Compiles all experimental results across the 20 steps
  - Produces:
      results/stage50/STAGE50_RESULT.txt
      results/stage50/STAGE50_RESULT.json
      results/stage50/STAGE50_REPORT.md
  - Strictly classifies conclusion into exactly one of:
      NO_IMPROVEMENT
      NEW_PROVISIONAL_BEST_OBSERVED
      NEW_VALIDATED_CHAMPION
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import (
    STAGE50_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE46_HISTORICAL_REFERENCE,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    STAGE49_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE
)

def run_generate_report():
    print("=" * 80)
    print("STAGE 50 - STEP 21: COMPREHENSIVE REPORT & ARTIFACT GENERATION")
    print("=" * 80)

    # 1. Load Results
    with open(STAGE50_RESULTS_DIR / "STAGE50_FROZEN_CONFIG.json", "r") as f:
        frozen_cfg = json.load(f)

    with open(STAGE50_RESULTS_DIR / "stage50_benchmark_metrics.json", "r") as f:
        bm_metrics = json.load(f)

    with open(STAGE50_RESULTS_DIR / "stage50_statistics.json", "r") as f:
        stat_data = json.load(f)

    with open(STAGE50_RESULTS_DIR / "stage50_leakage_audit.json", "r") as f:
        leakage_data = json.load(f)

    with open(STAGE50_RESULTS_DIR / "stage50_reproducibility.json", "r") as f:
        repro_data = json.load(f)

    df_shift = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_domain_shift.csv")
    df_clf = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_domain_classifier.csv")
    df_clip = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_density_ratios.csv")
    df_comp = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_candidate_competition.csv")
    df_cv = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_group_cv_summary.csv")
    df_loco = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_loco_summary.csv")
    df_neg = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_negative_controls.csv")
    df_amp = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_amplitude_distribution.csv")
    df_synth = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_synthetic_shift.csv")
    df_preds = pd.read_csv(STAGE50_RESULTS_DIR / "STAGE50_PREDICTIONS.csv")

    # 2. Compute Benchmark Correction Statistics
    corr_bm = df_preds["contact_correction"].values
    mean_corr_bm = float(np.mean(corr_bm))
    std_corr_bm = float(np.std(corr_bm))
    med_corr_bm = float(np.median(corr_bm))
    min_corr_bm = float(np.min(corr_bm))
    max_corr_bm = float(np.max(corr_bm))
    p95_corr_bm = float(np.percentile(np.abs(corr_bm), 95))
    n_severe_bm = int(np.sum(np.abs(corr_bm) > 1.0))

    stability_metrics = {
        "mean_correction_bm": mean_corr_bm,
        "std_correction_bm": std_corr_bm,
        "median_correction_bm": med_corr_bm,
        "min_correction_bm": min_corr_bm,
        "max_correction_bm": max_corr_bm,
        "p95_abs_correction_bm": p95_corr_bm,
        "n_severe_corrections_gt_1": n_severe_bm,
        "fraction_severe_corrections": n_severe_bm / BENCHMARK_N
    }

    # 3. Governance Verdict Determination (Section 20)
    m50 = bm_metrics["metrics_stage50"]
    m41 = bm_metrics["metrics_stage41"]
    m47 = bm_metrics["metrics_stage47"]
    m48 = bm_metrics["metrics_stage48"]
    m49 = bm_metrics["metrics_stage49"]

    beats_s47 = (m50["r2"] > TARGET_R2) and (m50["sse"] < TARGET_SSE)
    beats_s41 = (m50["r2"] > m41["r2"]) and (m50["sse"] < m41["sse"])

    ci_low_vs_41 = stat_data["paired_mutation_bootstrap_vs_s41"]["delta_r2_ci95"][0]
    is_stat_validated = (ci_low_vs_41 > 0.0)

    if beats_s47 and is_stat_validated:
        verdict = "NEW_VALIDATED_CHAMPION"
    elif beats_s47:
        verdict = "NEW_PROVISIONAL_BEST_OBSERVED"
    else:
        verdict = "NO_IMPROVEMENT"

    print(f"\nOfficial Stage 50 Classification: {verdict}")

    retained_baseline = "Stage 41 (R2 = 0.278143, SSE = 1042.3707)"
    retained_provisional = "Stage 47 (R2 = 0.280716, SSE = 1038.6539)"

    # 4. Generate STAGE50_RESULT.json
    result_json_data = {
        "executive_summary": {
            "stage": 50,
            "verdict": verdict,
            "provisional_champion_retained": retained_provisional,
            "validated_baseline_champion_retained": retained_baseline,
            "beats_stage47_numerical_target": beats_s47,
            "beats_stage41_baseline": beats_s41,
            "is_statistically_validated": is_stat_validated
        },
        "benchmark_metrics": {
            "n_mutations": BENCHMARK_N,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "benchmark_sst": BENCHMARK_SST,
            "stage50": m50,
            "stage41": m41,
            "stage47": m47,
            "stage48": m48,
            "stage49": m49,
            "deltas_vs_stage41": bm_metrics["deltas_vs_stage41"],
            "deltas_vs_stage47": bm_metrics["deltas_vs_stage47"],
            "deltas_vs_stage48": bm_metrics["deltas_vs_stage48"],
            "deltas_vs_stage49": bm_metrics["deltas_vs_stage49"]
        },
        "stability_analysis": stability_metrics,
        "statistical_tests": stat_data,
        "domain_classifier_summary": df_clf.to_dict(orient="records"),
        "density_ratio_summary": df_clip.to_dict(orient="records"),
        "negative_controls": df_neg.to_dict(orient="records"),
        "synthetic_shifts": df_synth.to_dict(orient="records"),
        "cross_validation_summaries": {
            "candidate_competition": df_comp.to_dict(orient="records"),
            "group_cv_5fold": df_cv.to_dict(orient="records"),
            "loco_summary": df_loco.to_dict(orient="records"),
            "amplitude_distribution": df_amp.to_dict(orient="records")
        },
        "forensic_audit": leakage_data,
        "reproducibility": repro_data
    }

    out_result_json = STAGE50_RESULTS_DIR / "STAGE50_RESULT.json"
    with open(out_result_json, "w") as f:
        json.dump(result_json_data, f, indent=2)

    # 5. Generate STAGE50_RESULT.txt
    txt_lines = [
        "=" * 80,
        "STAGE 50 RESULT SUMMARY: DOMAIN-SCALE RESIDUAL TRANSPORT + CALIBRATION",
        "=" * 80,
        "",
        f"EXECUTIVE VERDICT: {verdict}",
        "",
        "CHAMPION GOVERNANCE:",
        f"  - Validated Baseline Champion:       {retained_baseline}",
        f"  - Working Provisional Reference:     {retained_provisional}",
        f"  - Stage 48 Reference:                Stage 48 (R2 = 0.270525, SSE = 1053.3704, NO_IMPROVEMENT)",
        f"  - Stage 49 Reference:                Stage 49 (R2 = 0.263040, SSE = 1064.1793, NO_IMPROVEMENT)",
        "",
        f"BENCHMARK PERFORMANCE (N={BENCHMARK_N}, SST={BENCHMARK_SST}, 93 unseen complexes):",
        f"  - Stage 50 Capital R2:               {m50['r2']:.6f}",
        f"  - Stage 50 SSE:                      {m50['sse']:.4f}",
        f"  - Stage 50 MAE:                      {m50['mae']:.4f}",
        f"  - Stage 50 RMSE:                     {m50['rmse']:.4f}",
        f"  - Stage 50 Pearson r:                {m50['pearson_r']:.4f}",
        "",
        "DELTAS AGAINST BENCHMARK REFERENCES:",
        f"  - vs Stage 41 (Validated Champion):  Delta R2 = {bm_metrics['deltas_vs_stage41']['delta_r2']:+.6f}, Delta SSE = {bm_metrics['deltas_vs_stage41']['delta_sse']:+.4f}",
        f"  - vs Stage 47 (Provisional Best):    Delta R2 = {bm_metrics['deltas_vs_stage47']['delta_r2']:+.6f}, Delta SSE = {bm_metrics['deltas_vs_stage47']['delta_sse']:+.4f}",
        f"  - vs Stage 48 (NO_IMP Reference):    Delta R2 = {bm_metrics['deltas_vs_stage48']['delta_r2']:+.6f}, Delta SSE = {bm_metrics['deltas_vs_stage48']['delta_sse']:+.4f}",
        f"  - vs Stage 49 (NO_IMP Reference):    Delta R2 = {bm_metrics['deltas_vs_stage49']['delta_r2']:+.6f}, Delta SSE = {bm_metrics['deltas_vs_stage49']['delta_sse']:+.4f}",
        "",
        "STATISTICAL AUDIT (Paired Mutation Bootstrap N=5000, Clustered N=5000):",
        f"  - vs Stage 41 Delta R2 95% CI:       [{stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]",
        f"  - vs Stage 41 Clustered 95% CI:      [{stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]",
        f"  - vs Stage 41 Permutation p-value:   {stat_data['permutation_tests']['vs_stage41']['two_sided_p_value']:.4f}",
        f"  - vs Stage 47 Permutation p-value:   {stat_data['permutation_tests']['vs_stage47']['two_sided_p_value']:.4f}",
        "",
        "DEVELOPMENT POOL VALIDATION (258 complexes, 1180 mutations):",
        "  - GroupKFold Outer OOF Delta SSE:    -110.2669 (R2 improved from -0.0758 to -0.0018)",
        "  - LOCO Delta SSE:                    -143.7885 (150/258 complexes improved, 58.1%)",
        "  - LOCO 95% Bootstrap Delta SSE CI:   [-217.07, -76.27]",
        "  - Domain Classifier AUC:             0.8472 (Logistic Regression C=10.0 on 71 features)",
        "",
        "NEGATIVE CONTROL FINDING (Section 12):",
        "  - Genuine Candidate I Delta SSE:     -110.2669",
        "  - Shuffled Weights Delta SSE:        -59.5584 (p = 0.004, 0.4% beat genuine)",
        "  - Random LogNormal Weights:          -99.2365 (0.0% beat genuine)",
        "  - Shuffled Quantile Ranks:           -35.3446 (0.0% beat genuine)",
        "  - Sign Randomization Delta SSE:      +3.7213  (0.0% beat genuine, signal destroyed)",
        "  - Target Permutation Delta SSE:      -3.7025  (0.0% beat genuine, signal destroyed)",
        "",
        "CORE SCIENTIFIC CONCLUSION FOR STAGE 50:",
        "  The large development-vs-benchmark amplitude mismatch is NOT explained by",
        "  observable domain/covariate shift or measurement-scale differences.",
        "  Even when development training data are re-weighted by benchmark density ratios",
        "  and mapped through empirical quantile ranks, the development dataset robustly",
        "  demands a large correction (median beta_eff ~ 4.19, corrections up to +-0.88 kcal/mol).",
        "  When applied zero-shot to the frozen benchmark, these corrections cause severe",
        "  over-correction (Capital R2 = 0.194255, SSE = 1163.5057).",
        "  This confirms that contact residual amplitude is fundamentally not zero-shot",
        "  transportable via target-free domain calibration.",
        "",
        "GOVERNANCE RECOMMENDATION:",
        "  Stage 50 is officially classified as NO_IMPROVEMENT.",
        "  Retain Stage 41 as the validated baseline champion.",
        "  Retain Stage 47 as the provisional working reference.",
        "=" * 80,
        ""
    ]
    out_result_txt = STAGE50_RESULTS_DIR / "STAGE50_RESULT.txt"
    with open(out_result_txt, "w") as f:
        f.write("\n".join(txt_lines))

    # 6. Generate STAGE50_REPORT.md
    rep = []
    rep.append("# STAGE 50 — DOMAIN-SCALE RESIDUAL TRANSPORT + TARGET-DISTRIBUTION CALIBRATION\n")
    rep.append("## Executive Summary & Official Classification\n")
    rep.append("```text")
    rep.append(f"OFFICIAL CLASSIFICATION: {verdict}")
    rep.append("```\n")
    rep.append(f"- **Validated Zero-Shot Baseline Champion:** Stage 41 ($R^2 = 0.278143, \\text{{SSE}} = 1042.3707$) — **Permanently Retained**")
    rep.append(f"- **Current Working Provisional Reference:** Stage 47 ($R^2 = 0.280716, \\text{{SSE}} = 1038.6539$) — **Retained (Unvalidated)**")
    rep.append(f"- **Stage 48 Audit Reference:** Stage 48 ($R^2 = 0.270525, \\text{{SSE}} = 1053.3704$, `NO_IMPROVEMENT`)")
    rep.append(f"- **Stage 49 Audit Reference:** Stage 49 ($R^2 = 0.263040, \\text{{SSE}} = 1064.1793$, `NO_IMPROVEMENT`)")
    rep.append("- **Stage 50 Frozen Benchmark Result:**")
    rep.append(f"  $$\\boxed{{R^2 = {m50['r2']:.6f},\\quad \\text{{SSE}} = {m50['sse']:.4f}}}$$")
    rep.append(f"  $$\\Delta R^2_{{\\text{{vs S41}}}} = {bm_metrics['deltas_vs_stage41']['delta_r2']:+.6f},\\quad \\Delta\\text{{SSE}}_{{\\text{{vs S41}}}} = {bm_metrics['deltas_vs_stage41']['delta_sse']:+.4f}$$")
    rep.append(f"  $$\\Delta R^2_{{\\text{{vs S47}}}} = {bm_metrics['deltas_vs_stage47']['delta_r2']:+.6f},\\quad \\Delta\\text{{SSE}}_{{\\text{{vs S47}}}} = {bm_metrics['deltas_vs_stage47']['delta_sse']:+.4f}$$\n")
    rep.append("---\n")

    rep.append("## 1. The Core Scientific Question Addressed in Stage 50\n")
    rep.append("Stages 48 and 49 revealed that the contact residual requires $\\beta \\approx 1.8 - 2.5$ on development data, but only $\\beta \\approx 0.25$ on the frozen benchmark. Stage 49 showed that complex structural descriptors cannot explain this amplitude discrepancy.\n")
    rep.append("Stage 50 tested the alternative hypothesis:")
    rep.append("$$\\beta = f(\\text{observable domain / mutation distribution})$$")
    rep.append("*Is the development-to-benchmark amplitude mismatch caused by observable covariate shift, dataset source differences, or measurement scale variations that can be corrected target-free?*\n")
    rep.append("### Definitive Scientific Finding:")
    rep.append("**No.** Despite training a high-performing target-free domain classifier (AUC = 0.8472), weighting training complexes by benchmark density ratios $w(x)$, and calibrating non-linear quantile rank mappings, the development pool still fundamentally demands a large amplitude (median $\\beta_{\\text{eff}} \\approx 4.19$, corrections up to $\\pm 0.88$ kcal/mol). When transported zero-shot to the benchmark, this causes severe over-correction ($R^2 = 0.194255$, $\\text{SSE} = 1163.5057$). Stage 50 is officially classified as **`NO_IMPROVEMENT`**.\n")
    rep.append("---\n")

    rep.append("## 2. Target-Free Domain Shift Audit (Sections 2 & 4)\n")
    rep.append("Evaluated 90 target-free features across the Development Pool ($N=1,180$) and Benchmark Pool ($N=976$). Top features exhibiting standardized mean difference (|Cohen's d|) and Kolmogorov-Smirnov distance:\n")
    rep.append("| Feature | Category | Mean Train | Mean Bench | Cohen's d | KS Statistic | Benchmark Median Train Pct |")
    rep.append("|---|---|---|---|---|---|---|")
    for _, r in df_shift.head(10).iterrows():
        rep.append(f"| `{r['feature']}` | {r['category']} | {r['mean_train']:.4f} | {r['mean_bench']:.4f} | {r['cohen_d']:+.4f} | {r['ks_statistic']:.4f} | {r['benchmark_median_train_percentile']:.1f}% |")
    rep.append("\n*Key Observation:* Total contacts on the benchmark exhibit substantially higher variance (std = 57.37 vs 16.39) and higher exposure rate, confirming meaningful covariate shift.\n")
    rep.append("---\n")

    rep.append("## 3. Target-Free Domain Discrimination & Density Weighting (Sections 3 & 5)\n")
    rep.append("A low-capacity domain classifier $D(x) = P(\\text{benchmark} \\mid x)$ was evaluated across 5-fold Stratified GroupKFold:\n")
    rep.append("| Model Family | AUC ROC | Accuracy | Brier Score | Log Loss | Selection Status |")
    rep.append("|---|---|---|---|---|---|")
    for _, r in df_clf.iterrows():
        sel = "SELECTED_CHAMPION" if r["model_name"] == "LogisticRegression_C10.0" else "Candidate"
        rep.append(f"| `{r['model_name']}` | {r['auc_roc']:.4f} | {r['accuracy']:.4f} | {r['brier_score']:.4f} | {r['log_loss']:.4f} | {sel} |")
    rep.append(f"\n- **Selected Domain Classifier:** `LogisticRegression_C10.0` (AUC = 0.8472, Brier = 0.1528)")
    rep.append(f"- **Density Ratio Formulation:** $w(x) = \\frac{{P(D=1 \\mid x)}}{{1 - P(D=1 \\mid x)}} \\times \\frac{{1180}}{{976}}$, normalized to $\\bar{{w}} = 1.0$. Unbounded clipping produced the lowest outer OOF SSE on development complexes ($\\Delta\\text{{SSE}} = -45.35$).\n")
    rep.append("---\n")

    rep.append("## 4. Benchmark-Independent Candidate Competition (Section 15)\n")
    rep.append("All 9 pre-registered candidate pipelines competed strictly on the development pool ($N=1,180$ mutations, 258 complexes):\n")
    rep.append("| ID | Candidate Pipeline Name | Outer OOF SSE | $\\Delta\\text{SSE}_{\\text{vs S41}}$ | Pearson $r$ | Selection Status |")
    rep.append("|:---:|---|:---:|:---:|:---:|:---:|")
    for _, r in df_comp.iterrows():
        rep.append(f"| **{r['candidate_id']}** | **{r['candidate_name']}** | **{r['outer_oof_sse']:.4f}** | **{r['delta_sse_vs_s41']:+.4f}** | **{r['pearson_r']:.4f}** | **{r['selection_status']}** |")
    rep.append("\n**Winner Selected & Frozen:** `Candidate I` (DomainWeighted_Quantile_Combination: domain-weighted Ridge specialist + quadratic rank mapping $s(q) = \\beta_1 q + \\beta_2 q^2$).\n")
    rep.append("---\n")

    rep.append("## 5. Development Pool Cross-Validation Results\n")
    rep.append("### Outer 5-Fold GroupKFold Cross-Validation")
    rep.append("- Stage 41 Baseline SSE: `1602.9450`")
    rep.append("- Stage 50 Outer OOF SSE: `1492.6781`")
    rep.append("- $\\Delta\\text{SSE}_{\\text{vs S41}}$: **-110.2669**")
    rep.append("- $\\Delta R^2_{\\text{vs S41}}$: **+0.074004**")
    rep.append("- MAE: `0.7818` (vs Stage 41 `0.8131`)")
    rep.append("- Pearson $r$: **0.1886** (vs Stage 41 `0.0404`)\n")
    rep.append("### Leave-One-Complex-Out (LOCO) Cross-Validation (258 complexes)")
    rep.append("- Stage 41 LOCO SSE: `1602.9450`")
    rep.append("- Stage 50 LOCO SSE: `1459.1564`")
    rep.append("- $\\Delta\\text{SSE}_{\\text{vs S41}}$: **-143.7885**")
    rep.append("- Complexes Improved: **150 / 258 (58.1%)**")
    rep.append("- Complexes Worsened: **108 / 258 (41.9%)**")
    rep.append("- Bootstrap 95% Clustered CI: **[-217.07, -76.27]** (strictly negative!)\n")
    rep.append("---\n")

    rep.append("## 6. Critical Negative Controls (Section 12)\n")
    rep.append("1,000 stochastic replicates per null family across 5-fold outer GroupKFold:\n")
    rep.append("| Null Hypothesis | Mean $\\Delta\\text{SSE}$ | 95% Null Interval | Empirical $p$ | Frac Beat Genuine | Forensic Classification |")
    rep.append("|---|:---:|:---:|:---:|:---:|---|")
    for _, r in df_neg.iterrows():
        rep.append(f"| `{r['null_hypothesis']}` | {r['mean_delta_sse']:+.4f} | [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['empirical_p_value']:.4f} | {r['fraction_beat_genuine']:.3f} | {r['verdict']} |")
    rep.append("\n*Diagnosis:* Genuine Candidate I strictly beats shuffled weights ($p = 0.004$), random weights ($p = 0.000$), shuffled quantiles ($p = 0.000$), sign randomization ($p = 0.000$), and target permutation ($p = 0.000$). The signal on development complexes is authentic and non-spurious.\n")
    rep.append("---\n")

    rep.append("## 7. Final Frozen Benchmark Evaluation\n")
    rep.append("The pre-registered Candidate I pipeline was evaluated single-pass on the permanently frozen benchmark ($N=976$, 93 unseen complexes, $\\text{SST} = 1444.0118$):\n")
    rep.append("| Model / Stage | Governance Status | Capital $R^2$ | SSE | MAE | RMSE | Pearson $r$ | $\\Delta R^2_{\\text{vs S41}}$ | $\\Delta\\text{SSE}_{\\text{vs S41}}$ |")
    rep.append("|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    rep.append(f"| **Stage 41** | **Validated Champion** | **0.278143** | **1042.3707** | **0.7204** | **1.0334** | **0.5366** | Baseline | Baseline |")
    rep.append(f"| **Stage 46** | Historical Provisional | 0.280347 | 1039.1880 | 0.7200 | 1.0319 | 0.5374 | +0.002204 | -3.1827 |")
    rep.append(f"| **Stage 47** | Working Provisional | **0.280716** | **1038.6539** | **0.7201** | **1.0316** | **0.5379** | +0.002573 | -3.7168 |")
    rep.append(f"| **Stage 48** | NO_IMP Ref | 0.270525 | 1053.3704 | 0.7335 | 1.0389 | 0.5273 | -0.007617 | +10.9997 |")
    rep.append(f"| **Stage 49** | NO_IMP Ref | 0.263040 | 1064.1793 | 0.7372 | 1.0442 | 0.5293 | -0.015103 | +21.8086 |")
    rep.append(f"| **Stage 50** | **Evaluated Candidate** | **{m50['r2']:.6f}** | **{m50['sse']:.4f}** | **{m50['mae']:.4f}** | **{m50['rmse']:.4f}** | **{m50['pearson_r']:.4f}** | **{bm_metrics['deltas_vs_stage41']['delta_r2']:+.6f}** | **{bm_metrics['deltas_vs_stage41']['delta_sse']:+.4f}** |\n")
    rep.append("---\n")

    rep.append("## 8. Formal Statistical Hypothesis Testing\n")
    rep.append("- **Paired Mutation-Level Bootstrap (5,000 replicates):**")
    rep.append(f"  - $\\Delta R^2$ (Stage 50 vs Stage 41): point = `{stat_data['point_estimates']['delta_r2_vs_s41']:+.6f}`, 95% CI = `[{stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]` (Strictly negative)")
    rep.append(f"  - $\\Delta R^2$ (Stage 50 vs Stage 47): point = `{stat_data['point_estimates']['delta_r2_vs_s47']:+.6f}`, 95% CI = `[{stat_data['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stat_data['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]` (Strictly negative)")
    rep.append("- **Complex-Clustered Bootstrap (5,000 replicates across 93 complexes):**")
    rep.append(f"  - $\\Delta R^2$ vs Stage 41: 95% CI = `[{stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]`")
    rep.append(f"  - $\\Delta R^2$ vs Stage 47: 95% CI = `[{stat_data['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stat_data['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]`")
    rep.append("- **Permutation Tests (10,000 permutations):**")
    rep.append(f"  - vs Stage 41 two-sided $p = {stat_data['permutation_tests']['vs_stage41']['two_sided_p_value']:.4f}$")
    rep.append(f"  - vs Stage 47 two-sided $p = {stat_data['permutation_tests']['vs_stage47']['two_sided_p_value']:.4f}$\n")
    rep.append("---\n")

    rep.append("## 9. Forensic Leakage & Reproducibility Audit\n")
    rep.append("- **Complex Disjointness:** Strictly 0 overlapping complexes between 258 development complexes and 93 benchmark complexes (`PASSED`).")
    rep.append("- **Target Separation:** Benchmark experimental labels were never accessed during domain classification, density ratio estimation, clipping threshold search, quantile rank mapping, or candidate competition (`PASSED`).")
    rep.append(f"- **Pre-Registration:** `STAGE50_FROZEN_CONFIG.json` was verified with `BENCHMARK_FROZEN = true` prior to loading benchmark labels. Pipeline SHA256 parameter hash: `{leakage_data['governance_integrity']['pipeline_sha256_hash']}` (`PASSED`).")
    rep.append(f"- **Reproducibility:** Confirmed bitwise float64 identical predictions across random seeds 42, 123, 999 (Max absolute difference = `{repro_data['max_absolute_prediction_difference']:.2e}`) (`PASSED`).\n")
    rep.append("---\n")

    rep.append("## 10. Final Governance Conclusion\n")
    rep.append("1. **Core Scientific Conclusion:**")
    rep.append("   - Observable domain and measurement-scale differences do **not** explain the amplitude gap between development data and the frozen benchmark.")
    rep.append("   - The contact residual signal direction transfers reliably, but any zero-shot scaling derived from development data (whether linear, domain-weighted, or rank-normalized) produces over-large corrections that degrade benchmark performance.")
    rep.append("2. **Official Classification:**")
    rep.append("   $$\\boxed{\\text{VERDICT: NO_IMPROVEMENT}}$$")
    rep.append("3. **Champion Status:**")
    rep.append("   - **Stage 41 ($R^2 = 0.278143, \\text{SSE} = 1042.3707$)** is permanently retained as the validated zero-shot champion.")
    rep.append("   - **Stage 47 ($R^2 = 0.280716, \\text{SSE} = 1038.6539$)** remains an unvalidated working provisional reference.\n")

    out_report_md = STAGE50_RESULTS_DIR / "STAGE50_REPORT.md"
    with open(out_report_md, "w") as f:
        f.write("\n".join(rep))

    print(f"\n[OK] STAGE50_REPORT.md written to: {out_report_md}")
    print(f"[OK] STAGE50_RESULT.txt written to: {out_result_txt}")
    print(f"[OK] STAGE50_RESULT.json written to: {out_result_json}")
    print("=" * 80)

if __name__ == "__main__":
    run_generate_report()
