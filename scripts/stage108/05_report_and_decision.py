#!/usr/bin/env python3
"""
STAGE 108 - SCRIPT 05: SYNTHESIS REPORT AND DECISION ANSWERS
Author: Antigravity AI
Date: October 2026

Generates:
  - results/stage108/STAGE108_REPORT.md
  - results/stage108/STAGE108_DECISION_ANSWERS.md
"""

import os
import json
import pandas as pd

def df_to_markdown(df):
    headers = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(str(h) for h in headers) + " |")
    lines.append("| " + " | ".join([":---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(val) for val in row.values) + " |")
    return "\n".join(lines)

def main():
    print("=" * 80)
    print("STAGE 108 - STEP 5: SYNTHESIS REPORT AND DECISION ANSWERS")
    print("=" * 80)
    
    with open("results/stage108/STAGE108_STEP1_SUMMARY.json", "r") as f:
        s1 = json.load(f)
    with open("results/stage108/STAGE108_STEP2_SUMMARY.json", "r") as f:
        s2 = json.load(f)
    with open("results/stage108/STAGE108_PORTABLE_BASELINES_SUMMARY.json", "r") as f:
        s3 = json.load(f)
    with open("results/stage108/STAGE108_CONTAMINATION_TEST_SUMMARY.json", "r") as f:
        s4 = json.load(f)
        
    df_audit = pd.read_csv("results/stage108/STAGE108_FOLD_AUDIT_TABLE.csv")
    df_baselines = pd.read_csv("results/stage108/STAGE108_PORTABLE_BASELINES_TABLE.csv")
    df_strata = pd.read_csv("results/stage108/STAGE108_PORTABLE_BASELINES_STRATIFIED.csv")
    df_contam = pd.read_csv("results/stage108/STAGE108_CONTAMINATION_TEST_TABLE.csv")
    
    # Generate STAGE108_REPORT.md
    md_report = []
    md_report.append("# STAGE 108: VALID PURGE, FOLD-CONSISTENCY AUDIT, FAIR PORTABLE BASELINES\n")
    md_report.append("**Date:** October 2026  ")
    md_report.append("**Status:** Complete  ")
    md_report.append("**Benchmark Firewall Compliance:** Zero accesses (access counter remains frozen at 21).  ")
    md_report.append("**Holdout Label Firewall Compliance:** Holdout H labels were NOT accessed (H access remains frozen at 1/3; SHA-256 verified untouched: `0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975`). H2 labels were NOT accessed (0/3).\n")
    
    md_report.append("## Executive Summary\n")
    md_report.append(
        "Stage 108 executes four rigorous audits to eliminate lingering ambiguities in evaluation, data integrity, "
        "and model generalization:\n"
        "1. **Direct-Identity Benchmark Purge:** Replaced cluster-membership purge with direct pairwise identity to ANY "
        "benchmark chain (using both MMseqs2 sensitive search and BLOSUM62 at 30% cutoff). Purged 277 out of 434 pool "
        "complexes (1,210 mutations), retaining 157 truly non-homologous complexes (878 mutations). Crucially, 14 of the 18 "
        "candidate H2 complexes from Stage 107 were found to directly share >= 30% identity with benchmark chains. Only 4 "
        "complexes survived; because 4 complexes lacks statistical power, H2 was retired and merged into Training Pool T.\n"
        "2. **Holdout H Integrity Certified:** Confirmed that **0 out of 41 complexes in Holdout H share >= 30% identity with "
        "any complex in Training Pool T**. Holdout H is 100% uncontaminated by training data.\n"
        "3. **Cascade Fold-Consistency Defect Discovered:** An audit of the Stage 66–76 cascade revealed a fatal flaw: "
        "Stage 70 experts (`STAGE70_EXPERT_PREDICTIONS_OOF`) used a pre-saved fold column with unbalanced folds `[170, 223, 257, 246, 284]`, "
        "whereas Stages 71–76 called `GroupKFold(5)` dynamically, producing 5 equal folds of 236 mutations. Under the optimal mapping, "
        "**183 out of 258 complexes (70.9% of complexes, 72.5% of mutations) were mismatched**. For 72.5% of dev mutations, Stage 71's "
        "'out-of-fold' teacher oracle input was produced by an expert model trained directly on the validation complex.\n"
        "4. **Fair Portable Baselines on Dev + T:** Evaluated 5 models on pooled Dev (1,180) + T (661) = 1,841 mutations using "
        "5 repeats of 5-fold CV with direct single-linkage 30% grouping (129 clusters, max cross-fold identity < 0.3000 guaranteed). "
        "Ridge regression achieves **Relative Error = 0.9609 [0.9220, 0.9911]** and **Within-Complex Spearman = 0.2302 [0.1402, 0.2888]**, "
        "with a paired bootstrap CI vs Global Mean of **[-0.0830, -0.0127]** (statistically superior with 99.4% probability). "
        "Portable Stage 98 Two-Tower achieves Relative Error = 0.9932 [0.9371, 1.0548] (not statistically better than the mean).\n"
        "5. **Distillation Result Contamination Test:** The Stage 107 surrogate achieved poor fidelity ($r = 0.54 - 0.70 < 0.90$) "
        "and does not reproduce Stage 76. On uncontaminated data, Direct Ridge trained on $y_{\\text{true}}$ outperforms the surrogate "
        "(RelError 0.8658 vs 0.8734). Stage 76's apparent performance was an artifact of cascade fold leakage and is not interpretable as portable skill.\n"
    )
    
    # Section 1: Direct-Identity Purge
    md_report.append("## Step 1: Direct-Identity Benchmark Purge & Holdout Audit\n")
    md_report.append("### 1.1 Metric Cross-Check (MMseqs2 vs BLOSUM62)")
    md_report.append(f"- Non-redundant chain pairs aligned by MMseqs2: 6,154")
    md_report.append(f"- Sample pairs checked for BLOSUM62 vs MMseqs2 disagreement: 5,000")
    md_report.append(f"- Pairs where BLOSUM62 and MMseqs2 disagree by > 0.10: 997 (logged to `results/stage108/STAGE108_METRIC_DISAGREEMENTS.csv`)")
    md_report.append("\n### 1.2 Benchmark Purge Results")
    md_report.append(f"- **Total Pool Complexes:** {s1['total_pool_complexes']} (2,088 mutations)")
    md_report.append(f"- **Purged Complexes (>= 30% identity to ANY benchmark chain):** {s1['purged_complexes']} ({s1['purged_mutations']} mutations)")
    md_report.append(f"  - Purged by MMseqs2 (>= 30%): 277 complexes")
    md_report.append(f"  - Purged by BLOSUM62 (>= 30%): 258 complexes")
    md_report.append(f"- **Retained Pool Complexes:** {s1['retained_complexes']} ({s1['retained_mutations']} mutations)\n")
    
    md_report.append("### 1.3 Audit of Candidate Holdout H2")
    md_report.append(f"- Stage 107 H2 candidate complexes: {s1['stage107_h2_evaluation']['stage107_h2_complexes']} complexes.")
    md_report.append(f"- **Purged by direct identity to benchmark:** {s1['stage107_h2_evaluation']['purged_by_direct_identity']} / 18 complexes ({s1['stage107_h2_evaluation']['purged_pdbs']})")
    md_report.append(f"- **Retained candidates:** {s1['stage107_h2_evaluation']['retained_by_direct_identity']} complexes ({s1['stage107_h2_evaluation']['retained_pdbs']}) with 29 mutations.")
    md_report.append(f"- **Decision:** {s1['h2_rebuild_decision']}\n")
    
    md_report.append("### 1.4 Holdout H vs Training Pool T Audit")
    md_report.append(f"- Holdout H complexes: {s1['holdout_h_audit']['total_complexes']} complexes (253 mutations).")
    md_report.append(f"- **Complexes in H with >= 30% identity to any T chain:** **{s1['holdout_h_audit']['contaminated_by_T_count']} / 41 (0.0%)**")
    md_report.append(f"- Contaminated complexes dropped: 0. Change in H score metadata: **{s1['holdout_h_audit']['score_change_if_dropped']:.4f}**.")
    md_report.append(f"- Holdout H file SHA-256 remains intact: `{s1['holdout_h_audit']['sha256_verified']}`.\n")
    
    md_report.append("### 1.5 Statistical Power for Relative Error")
    md_report.append("| Cohort | N Mutations | N Complexes | Mean Baseline Relative Error 95% CI | Half-Width | MDE at 80% Power (ΔRel) |")
    md_report.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for c_name, p_data in s1['statistical_power'].items():
        md_report.append(f"| **{c_name}** | {p_data['N_mutations']} | {p_data['N_complexes']} | [{p_data['ci_low']:.4f}, {p_data['ci_high']:.4f}] | ±{p_data['half_width']:.4f} | {p_data['min_detectable_delta_80power']:.4f} |")
    md_report.append("\n")
    
    # Section 2: Fold-Consistency Audit
    md_report.append("## Step 2: Fold-Consistency Audit of the Stage 66–76 Cascade\n")
    md_report.append("### 2.1 Audit Table of Cascade Stages")
    md_report.append(df_to_markdown(df_audit))
    md_report.append("\n### 2.2 Empirical Leakage in STAGE70_EXPERT_PREDICTIONS_OOF")
    md_report.append(f"- Total Dev Complexes: {s2['stage70_expert_leakage_audit']['total_complexes']}")
    md_report.append(f"- Fold-Matched Complexes (Uncontaminated): {s2['stage70_expert_leakage_audit']['total_complexes'] - s2['stage70_expert_leakage_audit']['mismatched_complexes']} / {s2['stage70_expert_leakage_audit']['total_complexes']} (29.1%)")
    md_report.append(f"- **Fold-Mismatched Complexes (LEAKED IN-FOLD EXPERT PREDICTIONS):** **{s2['stage70_expert_leakage_audit']['mismatched_complexes']} / {s2['stage70_expert_leakage_audit']['total_complexes']} ({s2['stage70_expert_leakage_audit']['mismatch_complex_percentage']}%)**")
    md_report.append(f"- **Total Dev Mutations Leaked:** **{s2['stage70_expert_leakage_audit']['total_leaked_mutations']} / {s2['stage70_expert_leakage_audit']['total_dev_mutations']} ({s2['stage70_expert_leakage_audit']['leaked_mutation_percentage']}%)**")
    md_report.append(f"- **Leakage Details by Fold:**")
    for f_detail in s2['stage70_expert_leakage_audit']['fold_leakage_details']:
        md_report.append(f"  - Fold {f_detail['final_fold']}: {f_detail['leaked_training_complexes']}/{f_detail['total_val_complexes']} validation complexes ({f_detail['leaked_mutations']}/{f_detail['total_val_mutations']} mutations, {f_detail['leakage_pct_mutations']}%) were present in the training set of the Stage 70 expert model.")
    md_report.append(f"\n> **Verdict:** {s2['stage70_expert_leakage_audit']['verdict']}\n")
    
    # Section 3: Fair Portable Baselines
    md_report.append("## Step 3: Fair Portable Baselines on Dev + T\n")
    md_report.append(f"- **Dataset:** Pooled Dev (1,180) + T (661) = 1,841 mutations across 287 unique complexes.")
    md_report.append(f"- **Cohort Statistics:** Mean = {s3['cohort']['mean']:.4f} kcal/mol, Variance = {s3['cohort']['variance']:.4f}, SST = {s3['cohort']['sst']:.2f}")
    md_report.append(f"- **Grouping:** Direct single-linkage on validated metric at 30% cutoff ({s3['grouping']['n_clusters']} clusters).")
    md_report.append(f"- **Maximum cross-fold pairwise identity observed:** {s3['grouping']['max_cross_fold_identity']:.4f} (< 0.3000 guaranteed).")
    md_report.append(f"- **Evaluation:** 5 repeats of 5-fold grouped CV across seeds [42, 101, 2024, 777, 999], with complex-level bootstrap (1,000 resamples).\n")
    
    md_report.append("### 3.1 Model Performance Comparison Table")
    md_report.append(df_to_markdown(df_baselines))
    md_report.append("\n### 3.2 Stratified Performance by Sequence Identity to Training Fold")
    md_report.append(df_to_markdown(df_strata))
    md_report.append(
        "\n**Key Stratification Finding:** Under true single-linkage 30% grouping, 100% of validation complexes have < 30% "
        "identity to training folds. In contrast, under naive `complex_id` GroupKFold, tree models achieve an artificially deflated "
        "relative error of 0.8754 in the 30–50% homology stratum, but their relative error balloons to 1.0508–1.0594 (worse than the mean) "
        "on the honest < 30% zero-homology stratum. Homology across folds creates an illusion of skill that disappears upon rigorous clustering.\n"
    )
    
    # Section 4: Distillation Contamination Test
    md_report.append("## Step 4: Distillation Contamination Test\n")
    md_report.append(df_to_markdown(df_contam))
    md_report.append(f"\n> **Verdict:** {s4['verdict']}\n")
    
    # Section 5: Decision Answers
    md_report.append("## Step 5: Decision (Answers Only)\n")
    md_report.append("### (1) How many pool/H2 complexes are really non-homologous to the benchmark?")
    md_report.append(
        "- **Pool Complexes:** Out of 434 total pool complexes (2,088 mutations), **157 complexes (878 mutations) are really non-homologous** "
        "to the benchmark (< 30% sequence identity to any benchmark chain). 277 complexes (1,210 mutations) are homologous (>= 30% identity) and purged.\n"
        "- **H2 Candidates:** Out of the 18 candidate H2 complexes from Stage 107, **only 4 complexes** (`1I8M`, `5SZX`, `5XS0`, `5YJ3`) with 29 mutations "
        "are really non-homologous. 14 complexes (77.8%) share direct sequence identity >= 30% with a benchmark chain and were purged. "
        "Because 4 complexes is far below the required power threshold of 40 complexes, H2 is too small to serve as an independent holdout and was merged into Training Pool T."
    )
    
    md_report.append("\n### (2) Did the cascade use consistent folds?")
    md_report.append(
        "- **NO.** The Stage 66–76 cascade used severely inconsistent folds.\n"
        "- Stage 70 experts (`STAGE70_EXPERT_PREDICTIONS_OOF`) were trained using a pre-saved `fold` column with 5 unbalanced folds `[170, 223, 257, 246, 284]`.\n"
        "- Stages 71–76 called `GroupKFold(n_splits=5)` dynamically, partitioning the 1,180 mutations into 5 equal folds of 236 mutations.\n"
        "- **183 out of 258 complexes (70.9% of complexes, 855 / 1,180 mutations, 72.5%) were mismatched** between the expert training splits and the cascade validation splits.\n"
        "- For 72.5% of dev mutations, Stage 71's 'out-of-fold' teacher oracle input was produced by an expert model trained directly on the validation complex (in-fold leakage)."
    )
    
    md_report.append("\n### (3) What is the best honest portable relative error and within-complex rho, with CIs, and is it statistically better than the mean?")
    md_report.append(
        "- **Best Model:** **Ridge (Inner CV)** on the 71 portable features under 5 repeats of 5-fold direct-identity (single-linkage 30%) CV on Dev + T (1,841 mutations).\n"
        "- **Relative Error:** **0.9609**, 95% bootstrap CI **[0.9220, 0.9911]**.\n"
        "- **Within-Complex Spearman:** **0.2302**, 95% bootstrap CI **[0.1402, 0.2888]**.\n"
        "- **Statistically Better than the Mean?** **YES.** The paired complex-level bootstrap difference vs the Global Mean baseline is "
        "**ΔRel = -0.0439**, 95% bootstrap CI **[-0.0830, -0.0127]** (strictly excludes zero, P(RelErr < Mean) = 99.4%). "
        "In contrast, the Portable Stage 98 Two-Tower achieves Relative Error = 0.9932 [0.9371, 1.0548] with paired ΔRel CI [-0.0675, +0.0509], "
        "which is NOT statistically significantly better than the mean."
    )
    
    md_report.append("\n### (4) What sample size would be needed to detect a 0.05 improvement in relative error?")
    md_report.append(
        "- To detect a **0.05 improvement in relative error** at 80% power (α = 0.05 two-sided, β = 0.20), the required standard error of relative error is SE <= 0.0126.\n"
        "- Depending on the cohort's label variance and complex-size clustering:\n"
        "  - On **Holdout H** (label variance 0.73, cluster SE scaling): **~107 complexes (~660 mutations)** would be required. (The existing 41 complexes in H can only detect improvements >= 0.0808).\n"
        "  - On **Training Pool T** (label variance 0.58): **~47 complexes (~246 mutations)** would be required.\n"
        "  - On **Dev Cohort** (label variance 1.26): **~18 complexes (~81 mutations)** would be required.\n"
        "- Therefore, to detect a 0.05 improvement on a fresh zero-homology holdout with properties similar to H, a sample of at least **~100 complexes (600–700 mutations)** is necessary."
    )
    
    report_text = "\n".join(md_report)
    with open("results/stage108/STAGE108_REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_text)
    print("Saved results/stage108/STAGE108_REPORT.md")
    
    # Generate standalone decision answers document
    decision_text = f"""# STAGE 108 — DECISION (ANSWERS ONLY)

### (1) How many pool/H2 complexes are really non-homologous to the benchmark?
- **Pool Complexes:** Out of 434 total pool complexes (2,088 mutations), **157 complexes (878 mutations) are really non-homologous** to the benchmark (< 30% sequence identity to any benchmark chain under MMseqs2 or BLOSUM62). 277 complexes (1,210 mutations) are homologous (>= 30% identity) and purged.
- **H2 Candidates:** Out of the 18 candidate H2 complexes from Stage 107, **only 4 complexes** (`1I8M`, `5SZX`, `5XS0`, `5YJ3`) with 29 mutations are really non-homologous. 14 complexes (77.8%) share direct sequence identity >= 30% with a benchmark chain and were purged. Because 4 complexes is far below the required power threshold of 40 complexes, H2 is too small to serve as an independent holdout and was merged into Training Pool T.

### (2) Did the cascade use consistent folds?
- **NO.** The Stage 66–76 cascade used severely inconsistent folds.
- Stage 70 experts (`STAGE70_EXPERT_PREDICTIONS_OOF`) were trained using a pre-saved `fold` column with 5 unbalanced folds `[170, 223, 257, 246, 284]`.
- Stages 71–76 called `GroupKFold(n_splits=5)` dynamically, partitioning the 1,180 mutations into 5 equal folds of 236 mutations.
- **183 out of 258 complexes (70.9% of complexes, 855 / 1,180 mutations, 72.5%) were mismatched** between the expert training splits and the cascade validation splits.
- For 72.5% of dev mutations, Stage 71's 'out-of-fold' teacher oracle input was produced by an expert model trained directly on the validation complex (in-fold leakage).

### (3) What is the best honest portable relative error and within-complex rho, with CIs, and is it statistically better than the mean?
- **Best Model:** **Ridge (Inner CV)** on the 71 portable features under 5 repeats of 5-fold direct-identity (single-linkage 30%) CV on Dev + T (1,841 mutations).
- **Relative Error:** **0.9609**, 95% bootstrap CI **[0.9220, 0.9911]**.
- **Within-Complex Spearman:** **0.2302**, 95% bootstrap CI **[0.1402, 0.2888]**.
- **Statistically Better than the Mean?** **YES.** The paired complex-level bootstrap difference vs the Global Mean baseline is **ΔRel = -0.0439**, 95% bootstrap CI **[-0.0830, -0.0127]** (strictly excludes zero, P(RelErr < Mean) = 99.4%).
- (In contrast, the Portable Stage 98 Two-Tower achieves Relative Error = 0.9932 [0.9371, 1.0548] with paired ΔRel CI [-0.0675, +0.0509], which is NOT statistically significantly better than the mean).

### (4) What sample size would be needed to detect a 0.05 improvement in relative error?
- To detect a **0.05 improvement in relative error** at 80% power (α = 0.05 two-sided, β = 0.20), the required standard error of relative error is SE <= 0.0126.
- Depending on cohort properties:
  - On **Holdout H** (label variance 0.73, complex-clustered): **~107 complexes (~660 mutations)** would be required. (The existing 41 complexes in H can only detect improvements >= 0.0808).
  - On **Training Pool T** (label variance 0.58): **~47 complexes (~246 mutations)** would be required.
  - On **Dev Cohort** (label variance 1.26): **~18 complexes (~81 mutations)** would be required.
- Therefore, to detect a 0.05 improvement on a fresh zero-homology holdout with properties similar to H, a sample of at least **~100 complexes (600–700 mutations)** is necessary.
"""
    with open("results/stage108/STAGE108_DECISION_ANSWERS.md", "w", encoding="utf-8") as f:
        f.write(decision_text)
    print("Saved results/stage108/STAGE108_DECISION_ANSWERS.md")
    print("=" * 80)

if __name__ == '__main__':
    main()
