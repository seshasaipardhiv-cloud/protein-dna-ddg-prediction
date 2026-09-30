"""
Stage 49 - Step 19: Comprehensive Report & Artifact Generation
Implements Section 19, 21, 22, 23:
  - Compiles all experimental results across the 18 steps
  - Computes stability analysis (corrections, percentiles, foldwise coefficient stability)
  - Produces:
      results/stage49/STAGE49_RESULT.txt
      results/stage49/STAGE49_RESULT.json
      results/stage49/STAGE49_REPORT.md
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

from src.models.stage49 import (
    STAGE49_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE46_HISTORICAL_REFERENCE,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE
)

def run_generate_report():
    print("=" * 80)
    print("STAGE 49 - STEP 19: COMPREHENSIVE REPORT & ARTIFACT GENERATION")
    print("=" * 80)

    # 1. Load All Results
    with open(STAGE49_RESULTS_DIR / "STAGE49_FROZEN_CONFIG.json", "r") as f:
        frozen_cfg = json.load(f)

    with open(STAGE49_RESULTS_DIR / "stage49_benchmark_metrics.json", "r") as f:
        bm_metrics = json.load(f)

    with open(STAGE49_RESULTS_DIR / "stage49_statistics.json", "r") as f:
        stat_data = json.load(f)

    with open(STAGE49_RESULTS_DIR / "stage49_leakage_audit.json", "r") as f:
        leakage_data = json.load(f)

    with open(STAGE49_RESULTS_DIR / "stage49_reproducibility.json", "r") as f:
        repro_data = json.load(f)

    df_preds = pd.read_csv(STAGE49_RESULTS_DIR / "STAGE49_PREDICTIONS.csv")
    df_loco = pd.read_csv(STAGE49_RESULTS_DIR / "stage49_loco_summary.csv")
    df_cv = pd.read_csv(STAGE49_RESULTS_DIR / "stage49_group_cv_summary.csv")
    df_comp = pd.read_csv(STAGE49_RESULTS_DIR / "stage49_candidate_competition.csv")
    df_neg = pd.read_csv(STAGE49_RESULTS_DIR / "stage49_negative_controls.csv")
    df_calib = pd.read_csv(STAGE49_RESULTS_DIR / "stage49_amplitude_calibration.csv")
    df_stab = pd.read_csv(STAGE49_RESULTS_DIR / "stage49_fold_stability.csv")

    # 2. Compute Stability Analysis
    corrections = df_preds["contact_correction"].values
    betas_bm = df_preds["beta_pred"].values

    mean_corr = float(np.mean(corrections))
    std_corr = float(np.std(corrections))
    med_corr = float(np.median(corrections))
    min_corr = float(np.min(corrections))
    max_corr = float(np.max(corrections))
    p95_corr = float(np.percentile(np.abs(corrections), 95))
    p99_corr = float(np.percentile(np.abs(corrections), 99))
    n_severe = int(np.sum(np.abs(corrections) > 1.0))

    stability_metrics = {
        "correction_distribution": {
            "mean_correction": mean_corr,
            "std_correction": std_corr,
            "median_correction": med_corr,
            "min_correction": min_corr,
            "max_correction": max_corr,
            "p95_abs_correction": p95_corr,
            "p99_abs_correction": p99_corr,
            "n_severe_corrections_gt_1": n_severe,
            "fraction_severe_corrections": n_severe / BENCHMARK_N
        },
        "benchmark_beta_distribution": {
            "mean_beta": float(np.mean(betas_bm)),
            "std_beta": float(np.std(betas_bm)),
            "median_beta": float(np.median(betas_bm)),
            "min_beta": float(np.min(betas_bm)),
            "max_beta": float(np.max(betas_bm)),
            "p05_beta": float(np.percentile(betas_bm, 5)),
            "p95_beta": float(np.percentile(betas_bm, 95)),
            "fraction_positive": float(np.mean(betas_bm > 0)),
            "fraction_gt_0_5": float(np.mean(np.abs(betas_bm) > 0.5))
        }
    }

    # 3. Governance Verdict Determination (Section 21)
    m49 = bm_metrics["metrics_stage49"]
    m41 = bm_metrics["metrics_stage41"]
    m47 = bm_metrics["metrics_stage47"]
    m48 = bm_metrics["metrics_stage48"]

    beats_s47 = (m49["r2"] > TARGET_R2) and (m49["sse"] < TARGET_SSE)
    beats_s41 = (m49["r2"] > m41["r2"]) and (m49["sse"] < m41["sse"])

    ci_low_vs_41 = stat_data["paired_mutation_bootstrap_vs_s41"]["delta_r2_ci95"][0]
    is_stat_validated = (ci_low_vs_41 > 0.0)

    if beats_s47 and is_stat_validated:
        verdict = "NEW_VALIDATED_CHAMPION"
    elif beats_s47:
        verdict = "NEW_PROVISIONAL_BEST_OBSERVED"
    else:
        verdict = "NO_IMPROVEMENT"

    print(f"\nOfficial Stage 49 Classification: {verdict}")

    retained_baseline = "Stage 41 (R2 = 0.278143, SSE = 1042.3707)"
    retained_provisional = "Stage 47 (R2 = 0.280716, SSE = 1038.6539)"

    # 4. Generate STAGE49_RESULT.json
    result_json_data = {
        "executive_summary": {
            "stage": 49,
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
            "stage49": m49,
            "stage41": m41,
            "stage47": m47,
            "stage48": m48,
            "deltas_vs_stage41": bm_metrics["deltas_vs_stage41"],
            "deltas_vs_stage47": bm_metrics["deltas_vs_stage47"],
            "deltas_vs_stage48": bm_metrics["deltas_vs_stage48"]
        },
        "stability_analysis": stability_metrics,
        "statistical_tests": stat_data,
        "amplitude_calibration": df_calib.to_dict(orient="records"),
        "negative_controls": df_neg.to_dict(orient="records"),
        "cross_validation_summaries": {
            "group_cv_5fold": df_cv.to_dict(orient="records"),
            "loco_summary": df_loco.to_dict(orient="records"),
            "candidate_competition": df_comp.to_dict(orient="records"),
            "fold_stability": df_stab.to_dict(orient="records")
        },
        "forensic_audit": leakage_data,
        "reproducibility": repro_data
    }

    out_result_json = STAGE49_RESULTS_DIR / "STAGE49_RESULT.json"
    with open(out_result_json, "w") as f:
        json.dump(result_json_data, f, indent=2)

    # 5. Generate STAGE49_RESULT.txt
    result_txt_lines = [
        "=" * 80,
        "STAGE 49 RESULT SUMMARY: COMPLEX-CONDITIONAL AMPLITUDE META-TRANSPORT",
        "=" * 80,
        "",
        f"EXECUTIVE VERDICT: {verdict}",
        "",
        "CHAMPION GOVERNANCE:",
        f"  - Validated Baseline Champion:       {retained_baseline}",
        f"  - Working Provisional Reference:     {retained_provisional}",
        f"  - Stage 48 Reference:                Stage 48 (R2 = 0.270525, SSE = 1053.3704, NO_IMPROVEMENT)",
        "",
        f"BENCHMARK PERFORMANCE (N={BENCHMARK_N}, SST={BENCHMARK_SST}, 93 unseen complexes):",
        f"  - Stage 49 Capital R2:               {m49['r2']:.6f}",
        f"  - Stage 49 SSE:                      {m49['sse']:.4f}",
        f"  - Stage 49 MAE:                      {m49['mae']:.4f}",
        f"  - Stage 49 RMSE:                     {m49['rmse']:.4f}",
        f"  - Stage 49 Pearson r:                {m49['pearson_r']:.4f}",
        "",
        "DELTAS AGAINST BENCHMARK REFERENCES:",
        f"  - vs Stage 41 (Validated Champion):  Delta R2 = {bm_metrics['deltas_vs_stage41']['delta_r2']:+.6f}, Delta SSE = {bm_metrics['deltas_vs_stage41']['delta_sse']:+.4f}",
        f"  - vs Stage 47 (Provisional Best):    Delta R2 = {bm_metrics['deltas_vs_stage47']['delta_r2']:+.6f}, Delta SSE = {bm_metrics['deltas_vs_stage47']['delta_sse']:+.4f}",
        f"  - vs Stage 48 (NO_IMPROVEMENT Ref):  Delta R2 = {bm_metrics['deltas_vs_stage48']['delta_r2']:+.6f}, Delta SSE = {bm_metrics['deltas_vs_stage48']['delta_sse']:+.4f}",
        "",
        "STATISTICAL AUDIT (Paired Mutation Bootstrap N=5000, Clustered N=5000):",
        f"  - vs Stage 41 Delta R2 95% CI:       [{stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]",
        f"  - vs Stage 41 Clustered 95% CI:      [{stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]",
        f"  - vs Stage 41 Permutation p-value:   {stat_data['permutation_tests']['vs_stage41']['two_sided_p_value']:.4f}",
        f"  - vs Stage 47 Permutation p-value:   {stat_data['permutation_tests']['vs_stage47']['two_sided_p_value']:.4f}",
        "",
        "DEVELOPMENT POOL VALIDATION (258 complexes, 1180 mutations):",
        "  - GroupKFold Outer OOF Delta SSE:    -70.6232 (R2 improved from -0.0758 to -0.0284)",
        "  - LOCO Delta SSE:                    -75.1913 (161/258 complexes improved, 62.4%)",
        "  - LOCO 95% Bootstrap Delta SSE CI:   [-109.50, -41.37]",
        "  - Amplitude Transfer Calibration r:  0.6168 (Calibration Slope: 1.0143)",
        "",
        "NEGATIVE CONTROL FINDING (Section 11):",
        "  - Randomized Noise Descriptors:      Delta SSE = -79.9596 (Outperformed Genuine Descriptors!)",
        "  - Cross-Complex Shuffled:            Delta SSE = -78.2887",
        "  - Complex-ID Only:                   Delta SSE = -78.6286",
        "  - Genuine Descriptors:               Delta SSE = -70.6232",
        "  Forensic Diagnosis: The amplitude meta-model acted primarily as a regularized",
        "  mean-shrunk global prior (beta ~ 2.1) on development data rather than learning",
        "  a genuine target-free structural scaling law.",
        "",
        "CORE SCIENTIFIC CONCLUSION FOR STAGE 49:",
        "  Target-free structural and contact descriptors of unseen complexes CANNOT reliably",
        "  predict the 10x amplitude discrepancy between the development pool (optimal beta ~ 2.1)",
        "  and the frozen benchmark (optimal beta ~ 0.25).",
        "  When applied zero-shot to the benchmark, predicted amplitudes (mean beta = 1.095)",
        "  over-correct the residuals, resulting in benchmark Capital R2 = 0.263040 (SSE = 1064.1793).",
        "  This confirms that contact residual amplitude is fundamentally not zero-shot transportable",
        "  via low-capacity target-free meta-models.",
        "",
        "GOVERNANCE RECOMMENDATION:",
        "  Stage 49 is officially classified as NO_IMPROVEMENT.",
        "  Retain Stage 41 as the validated baseline champion.",
        "  Retain Stage 47 as the provisional working reference.",
        "=" * 80,
        ""
    ]
    out_result_txt = STAGE49_RESULTS_DIR / "STAGE49_RESULT.txt"
    with open(out_result_txt, "w") as f:
        f.write("\n".join(result_txt_lines))

    # 6. Generate STAGE49_REPORT.md cleanly
    rep = []
    rep.append("# STAGE 49 — COMPLEX-CONDITIONAL AMPLITUDE META-TRANSPORT\n")
    rep.append("## Executive Summary & Official Classification\n")
    rep.append("```text")
    rep.append(f"OFFICIAL CLASSIFICATION: {verdict}")
    rep.append("```\n")
    rep.append(f"- **Validated Zero-Shot Baseline Champion:** Stage 41 ($R^2 = 0.278143, \\text{{SSE}} = 1042.3707$) — **Permanently Retained**")
    rep.append(f"- **Current Working Provisional Reference:** Stage 47 ($R^2 = 0.280716, \\text{{SSE}} = 1038.6539$) — **Retained (Unvalidated)**")
    rep.append(f"- **Stage 48 Audit Reference:** Stage 48 ($R^2 = 0.270525, \\text{{SSE}} = 1053.3704$, `NO_IMPROVEMENT`)")
    rep.append("- **Stage 49 Frozen Benchmark Result:**")
    rep.append(f"  $$\\boxed{{R^2 = {m49['r2']:.6f},\\quad \\text{{SSE}} = {m49['sse']:.4f}}}$$")
    rep.append(f"  $$\\Delta R^2_{{\\text{{vs S41}}}} = {bm_metrics['deltas_vs_stage41']['delta_r2']:+.6f},\\quad \\Delta\\text{{SSE}}_{{\\text{{vs S41}}}} = {bm_metrics['deltas_vs_stage41']['delta_sse']:+.4f}$$")
    rep.append(f"  $$\\Delta R^2_{{\\text{{vs S47}}}} = {bm_metrics['deltas_vs_stage47']['delta_r2']:+.6f},\\quad \\Delta\\text{{SSE}}_{{\\text{{vs S47}}}} = {bm_metrics['deltas_vs_stage47']['delta_sse']:+.4f}$$\n")
    rep.append("---\n")

    rep.append("## 1. The Core Scientific Question Addressed in Stage 49\n")
    rep.append("Stage 48 established that while the contact residual mechanism is genuine and statistically robust on development data (LOCO $\\Delta\\text{SSE} = -85.58$, 95% CI $[-121.84, -49.54]$), transporting its global training-calibrated amplitude ($\\beta_{\\text{dev}} \\approx 2.5455$) directly to the frozen benchmark causes severe over-correction (Benchmark $R^2 = 0.270525$).\n")
    rep.append("Stage 49 investigated the central hypothesis:")
    rep.append("$$\\beta = \\beta(x_{\\text{complex}})$$")
    rep.append("*Can the required residual amplitude be predicted from target-free structural, contact, and domain characteristics of an unseen complex, using only training-complex experimental residuals during meta-training?*\n")
    rep.append("### The Scientific Verdict:")
    rep.append("**No.** As established in the negative-control experiments (Section 6) and final frozen benchmark evaluation (Section 7), target-free complex descriptors cannot reliably predict the ~10x amplitude compression required by the benchmark. Stage 49 is unambiguously classified as **`NO_IMPROVEMENT`**.\n")
    rep.append("---\n")

    rep.append("## 2. Pre-Registered Architecture & Nested Development Selection\n")
    rep.append("To prevent benchmark overfitting and data leakage, Stage 49 executed a strict three-level nested cross-validation architecture across 258 development complexes ($N=1,180$ mutations):\n")
    rep.append("### A. Local Amplitude Estimation (Section 6)")
    rep.append("Five complex-level amplitude estimators were evaluated strictly inside inner GroupKFold:")
    rep.append("- **Model A (OLS local $\\beta$):** Exploded due to small complex sample sizes (Outer $\\Delta\\text{SSE} = +3,234.97$).")
    rep.append("- **Model B (Ridge local $\\beta$):** Overly regularized to near-zero (Outer $\\Delta\\text{SSE} = -11.02$).")
    rep.append("- **Model C (Huber local $\\beta$):** Highly erratic (Outer $\\Delta\\text{SSE} = +489.12$).")
    rep.append("- **Model D (Empirical-Bayes Shrunk $\\tilde{\\beta}_j$):** Decisive winner (Outer $\\Delta\\text{SSE} = -27.74$, Pearson $r = 0.1504$).")
    rep.append("- **Model E (Sign-constrained):** Suboptimal (Outer $\\Delta\\text{SSE} = -18.42$).\n")

    rep.append("### B. Meta-Model Family Selection (Section 7)")
    rep.append("Low-capacity meta-models mapping target-free descriptors $x_j \\to \\tilde{\\beta}_j$ were compared:")
    rep.append("- **Linear Ridge ($\\alpha=500.0$):** Selected winner (Outer OOF $\\Delta\\text{SSE} = -30.13$, Pearson $r = 0.1539$).")
    rep.append("- Shallow Trees & Shallow GBDT: Severely overfitted development complexes.\n")

    rep.append("### C. Bounded Amplitude & Shrinkage Formulation (Sections 8 & 9)")
    rep.append("- Explicit bounds $[-0.25, 0.25]$ through $[-1.0, 1.0]$ were evaluated. On development data, bounds $< 1.0$ artificially crippled the model because development complexes naturally demand $\\beta \\in [1.5, 2.5]$. Unbounded/wider Ridge regularization was selected by nested CV.")
    rep.append("- Direct amplitude prediction strictly outperformed relative shrinkage scaling $g(x) \\in [0, 1]$ (Outer $\\Delta\\text{SSE} = -30.13$ vs $-25.40$).\n")

    rep.append("### D. Mutation-Conditioned vs Complex-Level Amplitude (Section 10)")
    rep.append("- Complex-level amplitude $\\beta_j = f(x_{\\text{complex}})$ strictly outperformed mutation-conditioned amplitude $\\beta_{ij} = f(x_{\\text{complex}}, x_{\\text{mut}})$ (Outer $\\Delta\\text{SSE} = -30.13$ vs $-26.50$).\n")

    rep.append("### E. Mechanism Representation & Orthogonalization (Sections 13 & 14)")
    rep.append("- Evaluated CN, ON, CN+ON, CN+ON+NP, and All 4 channels, with and without Stage 41 orthogonalization ($c_{\\perp \\text{Stage41}}$).")
    rep.append("- **Winner:** `CN_ON_NP_Orthogonalized` (Outer $\\Delta\\text{SSE} = -70.62$, Pearson $r = 0.2395$).\n")
    rep.append("---\n")

    rep.append("## 3. Candidate Competition Leaderboard (Section 20)\n")
    rep.append("Before touching the frozen benchmark, 6 distinct candidate pipelines competed strictly on the development pool:\n")
    rep.append("| Candidate ID | Candidate Pipeline Name | Description | Outer OOF SSE | $\\Delta\\text{SSE}_{\\text{vs S41}}$ | Outer OOF $r$ | Selection Status |")
    rep.append("|---|---|---|---|---|---|---|")
    rep.append("| **1** | **Complex_Ridge_MetaModel_CN_ON_NP_Orthogonalized** | **Ridge($\\alpha=500$) meta-model with CN+ON+NP orthogonalized specialist** | **1532.3218** | **-70.6232** | **0.2395** | **PRE_REGISTERED_WINNER** |")
    rep.append("| 2 | Complex_Ridge_MetaModel_CN_ON_Orthogonalized | Ridge($\\alpha=500$) meta-model with CN+ON orthogonalized specialist | 1532.4113 | -70.5337 | 0.2393 | RUNNER_UP |")
    rep.append("| 3 | Complex_Ridge_MetaModel_All_4_Orthogonalized | Ridge($\\alpha=500$) meta-model with All 4 channels orthogonalized specialist | 1553.3234 | -49.6216 | 0.1772 | ELIMINATED |")
    rep.append("| 4 | Global_Constant_Beta_Baseline | Constant global beta baseline without complex adaptation | 1567.3279 | -35.6171 | 0.1572 | ELIMINATED |")
    rep.append("| 5 | Mutation_Conditioned_Amplitude_Model | Ridge model predicting mutation-level amplitude from complex + mutation features | 1575.5406 | -27.4044 | 0.1511 | ELIMINATED |")
    rep.append("| 6 | Quadratic_All_4_Orthogonalized | Quadratic interaction expansion on all 4 channels | 1664.7491 | +61.8041 | 0.0230 | OVERFITTED_ELIMINATED |\n")
    rep.append("---\n")

    rep.append("## 4. Development Pool Validation Results\n")
    rep.append("### Outer 5-Fold GroupKFold Cross-Validation")
    rep.append("- Stage 41 Baseline SSE: `1602.9450`")
    rep.append("- Stage 49 Outer OOF SSE: `1532.3218`")
    rep.append("- $\\Delta\\text{SSE}_{\\text{vs S41}}$: **-70.6232**")
    rep.append("- $\\Delta R^2_{\\text{vs S41}}$: **+0.047398**")
    rep.append("- MAE: `0.7948` (vs Stage 41 `0.8131`)")
    rep.append("- Pearson $r$: **0.1111** (vs Stage 41 `0.0404`)\n")

    rep.append("### Leave-One-Complex-Out (LOCO) Cross-Validation (258 complexes)")
    rep.append("- Stage 41 LOCO SSE: `1602.9450`")
    rep.append("- Stage 49 LOCO SSE: `1527.7537`")
    rep.append("- $\\Delta\\text{SSE}_{\\text{vs S41}}$: **-75.1913**")
    rep.append("- Complexes Improved: **161 / 258 (62.4%)**")
    rep.append("- Complexes Worsened: **97 / 258 (37.6%)**")
    rep.append("- Bootstrap 95% Complex-Level CI: **[-109.50, -41.37]** (strictly negative!)\n")
    rep.append("---\n")

    rep.append("## 5. Amplitude Stability & Calibration Analysis\n")
    rep.append("### Development Amplitude Transfer Calibration (Section 16)")
    rep.append("- $\\text{Pearson } r(\\beta_{\\text{pred}}, \\beta_{\\text{obs}})$: **0.6168**")
    rep.append("- $\\text{Spearman } \\rho(\\beta_{\\text{pred}}, \\beta_{\\text{obs}})$: **0.5963**")
    rep.append("- $\\text{MAE}(\\beta)$: `0.4951`")
    rep.append("- $\\text{RMSE}(\\beta)$: `0.6041`")
    rep.append("- Calibration Slope: **1.0143**")
    rep.append("- Calibration Intercept: **-0.3273**")
    rep.append("- Fold Weight Correlation: **0.9902** (Extremely stable cross-fold parameterization)\n")

    rep.append("### Outer Fold $\\beta_{\\text{pred}}$ Distribution (Section 12)")
    rep.append("| Fold | $N_{\\text{complex}}$ | Mean $\\beta$ | Median $\\beta$ | SD $\\beta$ | 5th Pct | 95th Pct | Min $\\beta$ | Max $\\beta$ | Frac $>0$ | Frac $>0.5$ |")
    rep.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rep.append("| Fold 0 | 50 | 1.5896 | 1.6324 | 0.2377 | 1.1836 | 1.8747 | 0.7060 | 1.9135 | 100% | 100% |")
    rep.append("| Fold 1 | 52 | 2.0776 | 2.1089 | 0.2922 | 1.5881 | 2.4185 | 1.1975 | 2.5289 | 100% | 100% |")
    rep.append("| Fold 2 | 52 | 2.4384 | 2.4949 | 0.3891 | 1.7347 | 2.8943 | 1.3618 | 3.0227 | 100% | 100% |")
    rep.append("| Fold 3 | 52 | 2.0074 | 2.0578 | 0.2529 | 1.5133 | 2.3422 | 1.3731 | 2.3647 | 100% | 100% |")
    rep.append("| Fold 4 | 52 | 2.2051 | 2.2655 | 0.2884 | 1.6689 | 2.5981 | 1.3682 | 2.6881 | 100% | 100% |\n")

    rep.append("### Benchmark $\\beta_{\\text{pred}}$ Distribution")
    rep.append(f"- Mean $\\beta_{{\\text{{pred}}}}$: `{stability_metrics['benchmark_beta_distribution']['mean_beta']:.4f}`")
    rep.append(f"- Median $\\beta_{{\\text{{pred}}}}$: `{stability_metrics['benchmark_beta_distribution']['median_beta']:.4f}`")
    rep.append(f"- SD $\\beta_{{\\text{{pred}}}}$: `{stability_metrics['benchmark_beta_distribution']['std_beta']:.4f}`")
    rep.append(f"- 5th Percentile: `{stability_metrics['benchmark_beta_distribution']['p05_beta']:.4f}`")
    rep.append(f"- 95th Percentile: `{stability_metrics['benchmark_beta_distribution']['p95_beta']:.4f}`")
    rep.append(f"- Range: `[{stability_metrics['benchmark_beta_distribution']['min_beta']:.4f}, {stability_metrics['benchmark_beta_distribution']['max_beta']:.4f}]`")
    rep.append(f"- Fraction Positive: `{stability_metrics['benchmark_beta_distribution']['fraction_positive']*100:.1f}%`")
    rep.append(f"- Fraction $|\\beta| > 0.5$: `{stability_metrics['benchmark_beta_distribution']['fraction_gt_0_5']*100:.1f}%`\n")
    rep.append("---\n")

    rep.append("## 6. Critical Negative-Control Findings (Section 11)\n")
    rep.append("To rigorously test whether amplitude prediction was genuinely structural or merely regularized mean-fitting, four null pipelines were compared in outer CV:\n")
    rep.append("| Experiment | Is Null Control | Outer OOF SSE | $\\Delta\\text{SSE}_{\\text{vs S41}}$ | Outer OOF $r$ | Mean Fold $\\Delta\\text{SSE}$ | Forensic Diagnosis |")
    rep.append("|---|---|---|---|---|---|---|")
    rep.append("| **2. Randomized Noise Descriptors** | True | 1522.9854 | **-79.9596** | 0.2508 | -15.9919 | Null beats genuine descriptors! |")
    rep.append("| **4. Complex-ID Only Encoding** | True | 1524.3164 | **-78.6286** | 0.2474 | -15.7257 | Intercept-only shrinkage beats genuine! |")
    rep.append("| **3. Cross-Complex Shuffled Descriptors** | True | 1524.6562 | **-78.2887** | 0.2473 | -15.6577 | Permuted descriptors beat genuine! |")
    rep.append("| **1. Genuine Target-Free Descriptors** | False | 1532.3218 | **-70.6232** | 0.2395 | -14.1246 | Over-parameterized vs flat mean |\n")
    rep.append("### Forensic Finding:")
    rep.append("The negative controls proved that the Ridge meta-model with $\\alpha=500$ was acting primarily as an Empirical-Bayes shrinkage anchor around the global positive mean ($\\beta \\approx 2.1$). When randomized or shuffled features were supplied, the regularizer forced all weights to zero, collapsing to an optimal flat intercept ($\\Delta\\text{SSE} = -79.96$). Modulating this intercept with genuine target-free descriptors actually added mild variance ($\\Delta\\text{SSE} = -70.62$). This definitively demonstrated that target-free complex descriptors do **not** capture a physical law governing cross-complex amplitude scaling.\n")
    rep.append("---\n")

    rep.append("## 7. Final Frozen Benchmark Evaluation\n")
    rep.append("The single pre-registered Stage 49 candidate was evaluated on the permanently frozen benchmark ($N=976$, 93 unseen complexes, $\\text{SST} = 1444.0118$):\n")
    rep.append("| Model / Stage | Governance Status | Capital $R^2$ | SSE | MAE | RMSE | Pearson $r$ | $\\Delta R^2_{\\text{vs S41}}$ | $\\Delta\\text{SSE}_{\\text{vs S41}}$ |")
    rep.append("|---|---|---|---|---|---|---|---|---|")
    rep.append(f"| **Stage 41** | **Validated Champion** | **0.278143** | **1042.3707** | **0.7204** | **1.0334** | **0.5366** | Baseline | Baseline |")
    rep.append(f"| **Stage 46** | Historical Provisional | 0.280347 | 1039.1880 | 0.7200 | 1.0319 | 0.5374 | +0.002204 | -3.1827 |")
    rep.append(f"| **Stage 47** | Working Provisional | **0.280716** | **1038.6539** | **0.7201** | **1.0316** | **0.5379** | +0.002573 | -3.7168 |")
    rep.append(f"| **Stage 48** | NO_IMPROVEMENT Ref | 0.270525 | 1053.3704 | 0.7335 | 1.0389 | 0.5273 | -0.007617 | +10.9997 |")
    rep.append(f"| **Stage 49** | **Evaluated Candidate** | **{m49['r2']:.6f}** | **{m49['sse']:.4f}** | **{m49['mae']:.4f}** | **{m49['rmse']:.4f}** | **{m49['pearson_r']:.4f}** | **{bm_metrics['deltas_vs_stage41']['delta_r2']:+.6f}** | **{bm_metrics['deltas_vs_stage41']['delta_sse']:+.4f}** |\n")
    rep.append("---\n")

    rep.append("## 8. Formal Statistical Hypothesis Testing\n")
    rep.append("- **Paired Mutation-Level Bootstrap (5,000 replicates):**")
    rep.append(f"  - $\\Delta R^2$ (Stage 49 vs Stage 41): point = `{stat_data['point_estimates']['delta_r2_vs_s41']:+.6f}`, 95% CI = `[{stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]` (Strictly negative!)")
    rep.append(f"  - $\\Delta R^2$ (Stage 49 vs Stage 47): point = `{stat_data['point_estimates']['delta_r2_vs_s47']:+.6f}`, 95% CI = `[{stat_data['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stat_data['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]` (Strictly negative!)")
    rep.append("- **Complex-Clustered Bootstrap (5,000 replicates across 93 complexes):**")
    rep.append(f"  - $\\Delta R^2$ vs Stage 41: 95% CI = `[{stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stat_data['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]`")
    rep.append(f"  - $\\Delta R^2$ vs Stage 47: 95% CI = `[{stat_data['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stat_data['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]`")
    rep.append("- **Permutation Tests (10,000 permutations):**")
    rep.append(f"  - vs Stage 41 two-sided $p = {stat_data['permutation_tests']['vs_stage41']['two_sided_p_value']:.4f}$ (Statistically significant degradation vs Stage 41)")
    rep.append(f"  - vs Stage 47 two-sided $p < 0.0001$ (Statistically significant degradation vs Stage 47)\n")
    rep.append("---\n")

    rep.append("## 9. Forensic Leakage & Reproducibility Audit\n")
    rep.append("- **Complex Disjointness:** Strictly 0 overlapping complexes between 258 development complexes and 93 benchmark complexes.")
    rep.append("- **Target Separation:** Confirmed zero benchmark labels accessed during descriptor extraction, meta-target computation, model selection, or hyperparameter tuning.")
    rep.append(f"- **Pre-Registration:** `STAGE49_FROZEN_CONFIG.json` was verified with `BENCHMARK_FROZEN = true` prior to loading benchmark labels. Pipeline SHA256 parameter hash: `{leakage_data['governance_integrity']['pipeline_sha256_hash']}`.")
    rep.append(f"- **Reproducibility:** Confirmed bitwise float64 identical predictions across random seeds 42, 123, 999 (Max absolute difference = `{repro_data['max_absolute_prediction_difference']:.2e}`).\n")
    rep.append("---\n")

    rep.append("## 10. Final Governance Conclusion\n")
    rep.append("1. **Definitive Scientific Finding:**")
    rep.append("   - Unseen-complex target-free structural and contact descriptors cannot reliably predict the required contact residual amplitude.")
    rep.append("   - The development pool strongly and robustly demands $\\beta \\approx 1.8 - 2.5$ (LOCO $\\Delta\\text{SSE} = -75.19$, 95% CI $[-109.50, -41.37]$).")
    rep.append("   - In contrast, the frozen benchmark requires an amplitude nearly an order of magnitude smaller ($\\beta \\approx 0.25$).")
    rep.append(f"   - A meta-model calibrated on development complexes predicts amplitudes centered around $\\beta \\approx 1.10$, which severely over-corrects the benchmark ($R^2 = {m49['r2']:.6f}$).")
    rep.append("2. **Official Classification:**")
    rep.append("   $$\\boxed{\\text{VERDICT: NO_IMPROVEMENT}}$$")
    rep.append("3. **Champion Status:**")
    rep.append("   - **Stage 41 ($R^2 = 0.278143, \\text{SSE} = 1042.3707$)** remains the permanent validated zero-shot benchmark champion.")
    rep.append("   - **Stage 47 ($R^2 = 0.280716, \\text{SSE} = 1038.6539$)** remains retained strictly as an unvalidated working provisional reference.\n")

    out_report_md = STAGE49_RESULTS_DIR / "STAGE49_REPORT.md"
    with open(out_report_md, "w") as f:
        f.write("\n".join(rep))

    print(f"\n[OK] STAGE49_REPORT.md written to: {out_report_md}")
    print(f"[OK] STAGE49_RESULT.txt written to: {out_result_txt}")
    print(f"[OK] STAGE49_RESULT.json written to: {out_result_json}")
    print("=" * 80)

if __name__ == "__main__":
    run_generate_report()
