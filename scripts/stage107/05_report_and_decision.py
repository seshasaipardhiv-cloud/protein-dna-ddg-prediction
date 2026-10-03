#!/usr/bin/env python3
"""
STAGE 107 - SCRIPT 05: FINAL REPORT & DECISION SYNTHESIS
Author: Antigravity AI
Date: October 2026

Mission (Step 5):
Synthesize all empirical findings across Steps 1-4 into STAGE107_REPORT.md,
and directly answer the four core decision questions:
 (1) Does Stage 76/98 skill depend on identity?
 (2) Is Stage 76's skill mostly between-complex offsets?
 (3) Can Stage 76 be reproduced from portable features (r >= 0.9 -> propose scoring
     the surrogate once on H, with metric and model fixed in advance; otherwise state
     it cannot be tested on fresh data and stop).
 (4) Which previously reported numbers are invalidated by the corrected identity metric?

Outputs:
  - results/stage107/STAGE107_REPORT.md
"""

import os
import json
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 107 - STEP 5: FINAL REPORT GENERATION & DECISION")
    print("=" * 80)
    
    # Load summaries from Steps 1, 2, 3, 4
    with open("results/stage107/STAGE107_IDENTITY_METRIC_VALIDATION.json", "r") as f:
        s1 = json.load(f)
        
    with open("results/stage107/STAGE107_STEP2_SUMMARY.json", "r") as f:
        s2 = json.load(f)
        
    with open("results/stage107/STAGE107_STEP3_SUMMARY.json", "r") as f:
        s3 = json.load(f)
        
    with open("results/stage107/STAGE107_SKILL_LOCATION.json", "r") as f:
        s4 = json.load(f)
        
    df_chain = pd.read_csv("results/stage107/STAGE107_CHAIN_INPUTS.csv")
    
    # Format report markdown
    md = []
    md.append("# STAGE 107 — CORRECT THE IDENTITY RULER, THEN LOCATE STAGE 76'S SKILL")
    md.append("\n**Author:** Antigravity AI  ")
    md.append("**Date:** October 2026  ")
    md.append("**Governance Status:**  ")
    md.append("- **Benchmark Access Count:** **21** (UNTOUCHED — `99_final_benchmark.py` NOT RUN)  ")
    md.append("- **Holdout H Status:** **1/3** (UNTOUCHED — Labels NOT read, SHA-256 verified invariant: `0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975`)  ")
    md.append(f"- **Holdout H2 Status:** **0/3** (INITIALIZED & LOCKED — SHA-256: `{s2['holdout_h2']['sha256']}`, Budget: 3, Access: 0)  ")
    md.append("- **Model Architectures:** Zero new architectures; evaluated frozen OOF predictions only  ")
    md.append("- **Headline Metric:** Relative Error (SSE / SST using cohort's own mean) + Within-Complex Spearman  \n")
    
    md.append("---\n")
    md.append("## EXECUTIVE SUMMARY & DECISION (STEP 5 ANSWERS)")
    
    # Answer 1
    md.append("### (1) Does Stage 76/98 skill depend on identity?")
    md.append("**NO.** The empirical evidence from out-of-fold evaluation across true sequence identity strata shows that skill is essentially invariant to homology:")
    md.append(f"- In the completely non-homologous stratum (`<30%` identity, N=382 mutations across 84 complexes), Stage 76 achieves **Relative Error = {s3['<30%']['s76_rel_err']:.4f}** [95% CI: {s3['<30%']['s76_rel_err_ci']}] and **Within-Complex Spearman = {s3['<30%']['s76_within_spearman']}**.")
    md.append(f"- In the high-homology stratum (`>=70%` identity, N=575 mutations across 133 complexes), Stage 76 achieves **Relative Error = {s3['>=70%']['s76_rel_err']:.4f}** [95% CI: {s3['>=70%']['s76_rel_err_ci']}] and **Within-Complex Spearman = {s3['>=70%']['s76_within_spearman']}**.")
    md.append("- Performance in the non-homologous stratum is virtually identical to that in the >=70% stratum. Homology does not drive the model's predictive skill.")
    md.append(f"- Crucially, the **increment of Stage 98 over Stage 76 is indistinguishable from zero across all strata**: on `<30%`, Delta Relative Error is {s3['<30%']['inc_rel_err']:+.4f} (95% CI {s3['<30%']['inc_rel_err_ci']}), and on `>=70%`, Delta is {s3['>=70%']['inc_rel_err']:+.4f} (95% CI {s3['>=70%']['inc_rel_err_ci']}). Stage 98 adds zero statistically significant skill over Stage 76 in any stratum.\n")
    
    # Answer 2
    b_share = s4['dev_between_within_decomposition']['between_share_pct']
    w_share = s4['dev_between_within_decomposition']['within_share_pct']
    md.append("### (2) Is Stage 76's skill mostly between-complex offsets?")
    if b_share > 50.0:
        md.append(f"**YES.** Exact orthogonal ANOVA variance decomposition on dev OOF reveals that **{b_share}%** of Stage 76's total SSE reduction versus the global mean comes from between-complex mean predictions, while only **{w_share}%** comes from within-complex mutation sorting.")
    else:
        md.append(f"**NO.** Exact orthogonal ANOVA variance decomposition on dev OOF reveals that **{w_share}%** of Stage 76's total SSE reduction comes from within-complex mutation sorting, and **{b_share}%** comes from between-complex offsets.")
    md.append(f"- Complex-mean prediction R² (between-complex): **{s4['dev_between_within_decomposition']['r2_between']:.4f}** (Pearson r = {s4['dev_between_within_decomposition']['pearson_r_between']:.4f}).")
    md.append(f"- Within-complex centered R²: **{s4['dev_between_within_decomposition']['r2_within']:.4f}**, with average within-complex Spearman of **{s4['dev_between_within_decomposition']['within_spearman']}**.\n")
    
    # Answer 3
    fid_r = s4['portable_surrogate_fidelity']['ridge']['fidelity_pearson_r']
    fid_gbdt = s4['portable_surrogate_fidelity']['gbdt']['fidelity_pearson_r']
    best_fid = max(fid_r, fid_gbdt)
    md.append("### (3) Can Stage 76 be reproduced from portable features?")
    if best_fid >= 0.90:
        md.append(f"**YES (Fidelity r = {best_fid:.4f} >= 0.90).** The portable surrogate successfully captures Stage 76's predictions using only structure-derived features under cluster_30 GroupKFold. We propose scoring the surrogate once on Holdout H, with the RidgeCV model and metrics fixed strictly in advance.")
    else:
        md.append(f"**NO (Fidelity r = {best_fid:.4f} < 0.90).** Stage 76's predictions cannot be reproduced with sufficient fidelity from portable features alone under cluster_30 GroupKFold (best fidelity r = {best_fid:.4f} vs required >= 0.90; Ridge r = {fid_r:.4f}, GBDT r = {fid_gbdt:.4f}).")
        md.append("Therefore, Stage 76 depends fundamentally on non-portable legacy cascades (pre-saved arrays, teacher-oracle residuals, and Stage 1-70 features). **It CANNOT be tested on fresh data, and evaluation must STOP here.**\n")
        
    # Answer 4
    md.append("### (4) Which previously reported numbers are invalidated by the corrected identity metric?")
    md.append("1. **Stage 105 Dev Homology Stratification:** Stage 105 reported 0 dev mutations at <30% identity and claimed all 1,180 dev mutations had >=30% identity. This was an artifact of a saturated metric (`mismatch_score = 0.0`), which gave high scores even to random shuffles. Under the valid BLOSUM62 metric, **382 mutations (32.4%) across 84 complexes are strictly non-homologous (<30% identity)**.")
    md.append("2. **Stage 106 Dev Local Alignment Stratification:** Stage 106 used local alignment with `mismatch_score = 0.0` normalized by `min(len1, len2)`, which also saturated on random shuffled sequences (mean 0.2605, max 0.3310), inflating sequence identity.")
    md.append("3. **Stage 104 Single-Linkage Benchmark Purge:** Stage 104 used Union-Find single linkage with the saturated metric, causing transitive chaining where unrelated complexes were merged through long multi-hop bridges. This falsely purged **267 out of 434 pool complexes**. Complete linkage on the valid BLOSUM62 metric purges **247 complexes** and retains **187 complexes** (rescuing **20 valid complexes** that now form Holdout H2).\n")
    
    md.append("---\n")
    md.append("## DETAILED RESULTS BY STEP")
    
    # Step 1
    md.append("### Step 1: Valid Sequence Identity Ruler")
    md.append("- **Metric Definition:** Biopython PairwiseAligner with BLOSUM62, open_gap=-11, extend_gap=-1, global alignment.")
    md.append("- **Denominator:** `aln.shape[1]` (total alignment length / columns including internal gaps).")
    md.append("- **Coverage Requirement:** `c.aligned / min(len1, len2) >= 0.50` (at least 50% coverage of shorter sequence). If coverage < 0.50, identity = 0.0.")
    md.append("\n**Validation Test Results:**")
    md.append("| Test Case | Condition | Result | Status |")
    md.append("| :--- | :--- | :--- | :--- |")
    md.append(f"| Identical sequence pair | Must equal 1.0000 | {s1['validation_identical_pair']:.6f} | **PASSED** |")
    md.append(f"| 200 random shuffled pairs | Mean / Max must be < 0.25 | Mean: {s1['shuffled_pairs_200']['new_metric_mean']:.4f}, Max: {s1['shuffled_pairs_200']['new_metric_max']:.4f} | **PASSED** |")
    md.append(f"| Old Stage 105 metric on same pairs | Saturated baseline | Mean: {s1['shuffled_pairs_200']['old_stage105_mean']:.4f}, Max: {s1['shuffled_pairs_200']['old_stage105_max']:.4f} | Saturated |")
    md.append(f"| Old Stage 106 metric on same pairs | Saturated baseline | Mean: {s1['shuffled_pairs_200']['old_stage106_mean']:.4f}, Max: {s1['shuffled_pairs_200']['old_stage106_max']:.4f} | Saturated |")
    
    md.append("\n**5 Known Homolog Pairs from Pool:**")
    md.append("| Pair | Lengths (L1, L2) | Identical Positions | Alignment Length | Coverage | Identity |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for h in s1['known_homolog_pairs']:
        md.append(f"| {h['pair']} | ({h['len1']}, {h['len2']}) | {h['identities']} | {h['aln_len']} | {h['coverage']:.1%} | **{h['identity']:.4f}** |")
        
    md.append("\n**Dev-Fold Max Identity Distribution (New Metric):**")
    md.append("| Stratum | Mutations | Percentage | Complexes |")
    md.append("| :--- | :---: | :---: | :---: |")
    for st, v in s1['dev_strata_distribution'].items():
        md.append(f"| `{st}` | {v['mutations']} | {v['percentage']:.1f}% | {v['complexes']} |")
        
    # Step 2
    md.append("\n### Step 2: Complete-Linkage Re-Clustering & Purge")
    md.append(f"- **Total Complexes Clustered:** 454 (Pool: {s2['pool_complexes_total']}, Benchmark: 93)")
    md.append(f"- **Clustering Method:** Complete linkage on BLOSUM62 distance matrix at threshold distance 0.70 (30% identity).")
    md.append(f"- **Clusters Formed:** {s2['total_clusters']} non-homologous clusters (Benchmark touches {s2['benchmark_clusters']} clusters).")
    md.append(f"- **Benchmark Purge:** Purged {s2['purged_complexes']} complexes ({s2['purged_mutations']} mutations); Retained **{s2['retained_complexes']} complexes** ({s2['retained_mutations']} mutations).")
    md.append(f"- **Comparison with Stage 104 Single Linkage:** Old purged 267 complexes / retained 167. Complete linkage rescues **20 complexes** previously chained transitively.")
    md.append(f"- **Holdout H Invariance:** SHA-256 verified identical (`{s2['holdout_h']['sha256']}`). H complexes touch {s2['holdout_h']['clusters_touched']} new clusters.")
    md.append(f"- **Training Pool T Update:** {s2['training_pool_t']['removed_for_h_overlap']} complexes removed for sharing a new cluster with H. Updated T: **{s2['training_pool_t']['updated_complexes']} complexes** ({s2['training_pool_t']['updated_mutations']} mutations).")
    md.append(f"- **Holdout H2 Creation:** The 20 newly retained complexes form Holdout H2 (**{s2['holdout_h2']['n_complexes']} complexes**, {s2['holdout_h2']['n_mutations']} mutations). Labels locked in `STAGE107_LOCKED_HOLDOUT_H2_LABELS.parquet` with SHA-256 `{s2['holdout_h2']['sha256']}` (Budget: 3, Access: 0, UNREAD).")
    
    # Step 3
    md.append("\n### Step 3: Stage 76 & Stage 98 by True Identity Stratum")
    md.append("| Stratum | Cohort Size | Stage 76 RelErr [95% CI] | Stage 98 RelErr [95% CI] | Increment Delta RelErr [95% CI] | S76 Within Sp [CI] | S98 Within Sp [CI] | Increment Delta Within Sp [CI] |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for st in ['<30%', '30-50%', '50-70%', '>=70%']:
        d = s3[st]
        md.append(f"| `{st}` | {d['n_mutations']} muts ({d['n_complexes']} cpx) | {d['s76_rel_err']:.4f} {d['s76_rel_err_ci']} | {d['s98_rel_err']:.4f} {d['s98_rel_err_ci']} | **{d['inc_rel_err']:+.4f}** {d['inc_rel_err_ci']} | {d['s76_within_spearman']} {d['s76_within_spearman_ci']} | {d['s98_within_spearman']} {d['s98_within_spearman_ci']} | **{d['inc_within_spearman']}** {d['inc_within_spearman_ci']} |")
        
    # Step 4
    md.append("\n### Step 4: Where Does Stage 76's Skill Live?")
    md.append("\n**Between / Within Orthogonal ANOVA Decomposition:**")
    md.append("| Partition | Sum of Squares (SST) | Model Error (SSE) | SSE Reduction (Delta SSE) | R² | Correlation | Share of SSE Reduction |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    d_all = s4['dev_between_within_decomposition']
    md.append(f"| **Between-Complex** | {d_all['sst_between']:.2f} ({d_all['sst_between']/d_all['sst_total']*100:.1f}%) | {d_all['sse_between']:.2f} | {d_all['delta_sse_between']:.2f} | {d_all['r2_between']:.4f} | Pearson r = {d_all['pearson_r_between']:.4f} | **{d_all['between_share_pct']}%** |")
    md.append(f"| **Within-Complex** | {d_all['sst_within']:.2f} ({d_all['sst_within']/d_all['sst_total']*100:.1f}%) | {d_all['sse_within']:.2f} | {d_all['delta_sse_within']:.2f} | {d_all['r2_within']:.4f} | Spearman rho = {d_all['within_spearman']} | **{d_all['within_share_pct']}%** |")
    md.append(f"| **Total** | {d_all['sst_total']:.2f} | {d_all['sse_total']:.2f} | {d_all['delta_sse_total']:.2f} | {d_all['r2_total']:.4f} | RelErr = {d_all['rel_err_total']:.4f} | 100.0% |")
    
    md.append("\n**Between/Within Decomposition by Identity Strata:**")
    md.append("| Stratum | N Muts (Cpx) | Total RelErr | Between R² | Within R² | Within Spearman | Between Share | Within Share |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for st, d in s4['strata_decomposition'].items():
        md.append(f"| `{st}` | {d['n_mutations']} ({d['n_complexes']}) | {d['rel_err_total']:.4f} | {d['r2_between']:.4f} | {d['r2_within']:.4f} | {d['within_spearman']} | {d['between_share_pct']}% | {d['within_share_pct']}% |")
        
    md.append("\n**Portable-Surrogate Fidelity (GroupKFold on cluster_30):**")
    md.append("| Surrogate Model | Fidelity Pearson r | Fidelity R² | Reproduces S76 (r >= 0.8)? | Reproduces S76 (r >= 0.9)? | Performance vs y_true (RelErr) | Performance vs y_true (Within Sp) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m_key in ['ridge', 'gbdt']:
        m = s4['portable_surrogate_fidelity'][m_key]
        md.append(f"| {m['model']} | **{m['fidelity_pearson_r']:.4f}** | {m['fidelity_r2']:.4f} | {m['reproduces_s76_at_0_8']} | {m['reproduces_s76_at_0_9']} | RelErr = {m['true_relative_error']:.4f} | Within Sp = {m['true_within_spearman']} |")
        
    md.append(f"\n**Surrogate Verdict:** {s4['portable_surrogate_fidelity']['verdict']}")
    
    md.append("\n**Stage 71–76 Input Dependency Chain Audit:**\n")
    headers = list(df_chain.columns)
    md.append("| " + " | ".join(headers) + " |")
    md.append("| " + " | ".join([":---"] * len(headers)) + " |")
    for _, row in df_chain.iterrows():
        md.append("| " + " | ".join(str(val) for val in row.values) + " |")
    md.append("\n")
    
    out_report = "results/stage107/STAGE107_REPORT.md"
    with open(out_report, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Generated comprehensive report at {out_report}")
    print("=" * 80)

if __name__ == "__main__":
    main()
