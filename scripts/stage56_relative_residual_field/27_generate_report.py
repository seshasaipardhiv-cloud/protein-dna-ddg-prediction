"""
Stage 56 — Step 27: Generate final scientific report.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime, timezone

OUT = Path("results/stage56")

def to_md_table(df, cols=None):
    if cols:
        df = df[cols]
    header = "| " + " | ".join(df.columns) + " |"
    sep    = "|" + "|".join(["---"]*len(df.columns)) + "|"
    rows   = []
    for _, row in df.iterrows():
        parts = []
        for v in row.values:
            if isinstance(v, float):
                parts.append(f"{v:.4f}")
            else:
                parts.append(str(v))
        rows.append("| " + " | ".join(parts) + " |")
    return "\n".join([header, sep] + rows)

# Load all results
with open(OUT / "STAGE56_RESULT.json") as f:
    result = json.load(f)
with open(OUT / "stage56_statistical_tests.json") as f:
    stats = json.load(f)
with open(OUT / "stage56_leakage_audit.json") as f:
    leak = json.load(f)
with open(OUT / "stage56_reproducibility.json") as f:
    repro = json.load(f)

bm   = result["benchmark_metrics"]
gov  = result["governance_classification"]
sel  = result["selective_intervention_audit"]

cand_df = pd.read_csv(OUT / "stage56_candidate_competition.csv")
pb_df   = pd.read_csv(OUT / "stage56_pseudoblind_results.csv")
nc_df   = pd.read_csv(OUT / "stage56_negative_controls.csv")
ca_df   = pd.read_csv(OUT / "stage56_complex_analysis.csv")
corr_df = pd.read_csv(OUT / "stage56_signal_correlation.csv")
op_df   = pd.read_csv(OUT / "stage56_operator_graph.csv")

# Best candidate row
best_cand = cand_df.loc[cand_df["delta_sse"].idxmin()]

report_lines = [
    "# STAGE 56 FINAL SCIENTIFIC REPORT",
    "**Complex-Debiased Residual Field + Relative-Mutation Transfer + Latent Complex Prior**",
    "",
    f"- **Date / Timestamp:** {result['timestamp_utc']}",
    f"- **Governance Classification:** `{gov}`",
    f"- **Winning Development Candidate:** `{best_cand['candidate']}`",
    f"- **Frozen Baseline Anchor:** Stage 55 (`results/stage55/STAGE55_PREDICTIONS.csv`)",
    f"- **Permanent Working Baseline:** Stage 55 ($R^2 = {bm['r2_stage55']:.6f}$, $SSE = {bm['sse_stage55']:.4f}$)",
    "",
    "---",
    "",
    "## 1. Executive Summary & Core Hypothesis",
    "",
    "Previous stages (53–55) repeatedly attempted direct residual transport or policy-based intervention.",
    "Stage 56 transforms the problem from *direct residual estimation* into **relative-mutation transfer**:",
    "",
    "> *A large part of the remaining Stage-55 residual is a complex-level nuisance term,",
    "> while the transferable biological signal is the mutation's residual relative to other",
    "> mutations in the same complex.*",
    "",
    "### Mathematical Formulation",
    "",
    "Decompose residual:",
    "$$e_{55,i} = b_{c(i)} + \\delta_i + \\epsilon_i$$",
    "",
    "Central transformation (LOO-centered):",
    "$$z_i = e_i - \\operatorname{median}_{j \\in c(i), j \\neq i} e_j$$",
    "",
    "Three orthogonal signals:",
    "- **Signal A** ($\\hat{b}_c$): complex-level bias predictor (target-free complex fingerprint)",
    "- **Signal B** ($\\hat{\\delta}_i$): relative mutation residual field (GBR on mutation features)",
    "- **Signal C** ($\\hat{r}_i$): pairwise relational effect via mutation operator graph",
    "",
    "Final correction with relational trust gate:",
    "$$\\hat{y}_{56} = \\hat{y}_{55} + G_{\\mathrm{rel}}(x)\\, \\mathrm{clip}(\\alpha\\hat{\\delta}(x) + \\beta\\hat{r}(x) + \\gamma\\hat{b}(x),\\, -C_{\\max}, C_{\\max})$$",
    "",
    "with $LCB_U > 0$ gate for abstention.",
    "",
    "---",
    "",
    "## 2. Frozen Benchmark Results vs Stage 55 Baseline",
    "",
    "| Metric | Stage 55 (Permanent Baseline) | Stage 56 (This Stage) | $\\Delta$ vs Stage 55 |",
    "| :--- | :---: | :---: | :---: |",
    f"| **Capital $R^2$** | {bm['r2_stage55']:.6f} | **{bm['r2_stage56']:.6f}** | **{bm['delta_r2']:+.6f}** |",
    f"| **SSE** | {bm['sse_stage55']:.4f} | **{bm['sse_stage56']:.4f}** | **{bm['delta_sse']:+.4f}** |",
    f"| **Pearson $r$** | — | **{bm['pearson_r']:.4f}** | — |",
    f"| **MAE** | — | **{bm['mae']:.4f}** | — |",
    f"| **RMSE** | — | **{bm['rmse']:.4f}** | — |",
    "",
    f"*Note: Evaluated exactly once on $N={bm['n_benchmark']}$ benchmark mutations across ${bm['n_complexes']}$ unseen PDB complexes ($SST=1444.0118$).*",
    "",
    "### Selective Intervention Audit (Benchmark)",
    f"- **Active Mutations Modified:** {sel['active_count']}/{bm['n_benchmark']} ({sel['active_fraction']*100:.2f}%)",
    f"- **Abstained Mutations ($a=0$):** {sel['abstained_count']}/{bm['n_benchmark']} ({(1-sel['active_fraction'])*100:.2f}%)",
    "",
    "---",
    "",
    "## 3. Development Candidate Competition (Nested PDB-Grouped CV)",
    "",
    to_md_table(cand_df[["candidate","cmax","sse","delta_sse","dev_r2","active_pct"]].head(20)),
    "",
    "---",
    "",
    "## 4. Signal Correlation Analysis",
    "",
    "Signal correlation matrix (pre-orthogonalization):",
    "",
    to_md_table(corr_df),
    "",
    "---",
    "",
    "## 5. Pseudo-Blind Validation (300 splits, 15–25 complexes held out)",
    "",
    f"- **Median ΔSSE:** {pb_df['delta_sse'].median():.6f}",
    f"- **Mean ΔSSE:** {pb_df['delta_sse'].mean():.6f}",
    f"- **Fraction improved:** {pb_df['improved'].mean()*100:.1f}%",
    f"- **Pass (median<0):** {pb_df['delta_sse'].median() < 0}",
    "",
    "---",
    "",
    "## 6. Negative Controls",
    "",
    to_md_table(nc_df[["null_id","name","mean_delta_sse","median_delta_sse","std_delta_sse","ci_lo","ci_hi","frac_beat_s55"]]),
    "",
    "---",
    "",
    "## 7. Mutation Operator Graph",
    "",
    f"- **Total operators:** {len(op_df)}",
    f"- **Trusted (≥10 mut, ≥5 cid):** {op_df['trusted'].sum()}",
    "",
    "Top trusted operators by |μ_delta_shrunk|:",
    "",
    to_md_table(op_df[op_df["trusted"]].sort_values("mu_delta_shrunk", key=abs, ascending=False).head(8)[
        ["operator","n_mutations","n_complexes","mu_delta","mu_delta_shrunk","mad_delta"]
    ]),
    "",
    "---",
    "",
    "## 8. Complex-Level Analysis (Benchmark)",
    "",
    f"- **Improved complexes (ΔSSE<0):** {ca_df['improved'].sum()}/{len(ca_df)} ({ca_df['improved'].mean()*100:.1f}%)",
    f"- **Neutral complexes (ΔSSE=0):** {ca_df['neutral'].sum()}/{len(ca_df)} ({ca_df['neutral'].mean()*100:.1f}%)",
    f"- **Worsened complexes (ΔSSE>0):** {ca_df['worsened'].sum()}/{len(ca_df)} ({ca_df['worsened'].mean()*100:.1f}%)",
    f"- **Median complex ΔSSE:** {ca_df['delta_sse'].median():.6f}",
    f"- **Best complex:** {ca_df.loc[ca_df['delta_sse'].idxmin(),'complex_id']} (ΔSSE={ca_df['delta_sse'].min():.4f})",
    f"- **Worst complex:** {ca_df.loc[ca_df['delta_sse'].idxmax(),'complex_id']} (ΔSSE={ca_df['delta_sse'].max():.4f})",
    "",
    "---",
    "",
    "## 9. Statistical Significance Testing (Benchmark)",
    "",
    f"- **Paired Mutation Bootstrap (5,000 reps):** 95% CI [{stats['paired_mutation_bs_ci_lo']:.6f}, {stats['paired_mutation_bs_ci_hi']:.6f}], $p = {stats['paired_mutation_bs_p']:.4f}$",
    f"- **Complex-Clustered Bootstrap (5,000 reps):** 95% CI [{stats['pdb_clustered_bs_ci_lo']:.6f}, {stats['pdb_clustered_bs_ci_hi']:.6f}], $p = {stats['pdb_clustered_bs_p']:.4f}$",
    f"- **Paired Permutation Test (10,000 perms):** Two-sided $p = {stats['paired_permutation_p']:.4f}$",
    "",
    "---",
    "",
    "## 10. Leakage Audit",
    "",
    f"- Dev-benchmark complex overlap: {leak['n_overlap']} (required: 0)",
    f"- Decomp complexes in benchmark: {len(leak['decomp_cids_in_benchmark'])} (required: 0)",
    f"- Pairwise complexes in benchmark: {len(leak['pairwise_cids_in_benchmark'])} (required: 0)",
    f"- **LEAKAGE FREE:** {leak['leakage_free']}",
    "",
    "---",
    "",
    "## 11. Final Promotion Decision",
    "",
    "```text",
    "="*80,
    f"FINAL GOVERNANCE DECISION: {gov}",
    f"Stage 56 Benchmark R²:  {bm['r2_stage56']:.6f}",
    f"Stage 55 Baseline R²:   {bm['r2_stage55']:.6f} (Delta R²: {bm['delta_r2']:+.6f})",
    f"Benchmark SSE:          {bm['sse_stage56']:.4f} (Delta SSE: {bm['delta_sse']:+.4f})",
    "="*80,
    "```",
]

report = "\n".join(report_lines)
with open(OUT / "STAGE56_REPORT.md", "w", encoding="utf-8") as f:
    f.write(report)

print("=" * 70)
print("STAGE 56 — REPORT GENERATED")
print("=" * 70)
print(f"Governance: {gov}")
print(f"R² Stage56: {bm['r2_stage56']:.6f}")
print(f"SSE Stage56: {bm['sse_stage56']:.4f}")
print(f"Written → {OUT / 'STAGE56_REPORT.md'}")
