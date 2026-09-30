"""
Stage 51 - Step 17: Generate Full Report
Compiles all Stage 51 results into a comprehensive scientific report.

Outputs:
  - results/stage51/STAGE51_REPORT.md
  - results/stage51/STAGE51_RESULT.json
  - results/stage51/STAGE51_RESULT.txt
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import (
    STAGE51_RESULTS_DIR, STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION,
    BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST, TARGET_R2, TARGET_SSE,
    STAGE48_AUDIT_REFERENCE, STAGE49_AUDIT_REFERENCE, STAGE50_AUDIT_REFERENCE,
    compute_metrics
)


def run_generate_report():
    print("=" * 80)
    print("STAGE 51 - STEP 17: GENERATE FULL REPORT")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load all results
    with open(STAGE51_RESULTS_DIR / "STAGE51_FROZEN_CONFIG.json") as f:
        frozen_cfg = json.load(f)
    with open(STAGE51_RESULTS_DIR / "stage51_benchmark_metrics.json") as f:
        bm_metrics = json.load(f)
    with open(STAGE51_RESULTS_DIR / "stage51_statistics.json") as f:
        stats = json.load(f)
    with open(STAGE51_RESULTS_DIR / "stage51_candidate_selection.json") as f:
        selection = json.load(f)
    with open(STAGE51_RESULTS_DIR / "stage51_loco_stability.json") as f:
        loco = json.load(f)
    with open(STAGE51_RESULTS_DIR / "stage51_leakage_audit.json") as f:
        leakage = json.load(f)
    with open(STAGE51_RESULTS_DIR / "stage51_source_summary.json") as f:
        src_summary = json.load(f)
    with open(STAGE51_RESULTS_DIR / "stage51_amplitude_audit_summary.json") as f:
        amp_audit = json.load(f)

    df_loso = pd.read_csv(STAGE51_RESULTS_DIR / "stage51_loso_summary.csv")

    # Key values
    decision      = frozen_cfg["decision"]
    winner_id     = frozen_cfg["winner_candidate_id"]
    winner_params = frozen_cfg.get("winner_params") or {}
    winner_type   = winner_params.get("type", "none")

    m51 = bm_metrics["metrics_stage51"]
    m41 = bm_metrics["metrics_stage41"]
    m47 = bm_metrics["metrics_stage47"]
    delta_r2_vs_41  = bm_metrics["deltas_vs_stage41"]["delta_r2"]
    delta_sse_vs_41 = bm_metrics["deltas_vs_stage41"]["delta_sse"]
    delta_r2_vs_47  = bm_metrics["deltas_vs_stage47"]["delta_r2"]
    delta_sse_vs_47 = bm_metrics["deltas_vs_stage47"]["delta_sse"]
    beats_s41 = bm_metrics["success_status"]["beats_stage41"]
    beats_s47 = bm_metrics["success_status"]["beats_stage47"]

    ci95_vs_41 = stats["mutation_bootstrap"]["ci95_delta_r2_vs_s41"]
    p_perm     = stats["permutation_test"]["p_value"]
    stat_valid = stats["statistically_validated"]

    # Verdict
    if beats_s47 and stat_valid:
        verdict = "IMPROVEMENT_VALIDATED"
    elif beats_s41:
        verdict = "BEATS_STAGE41_UNVALIDATED"
    else:
        verdict = "NO_IMPROVEMENT"

    loso_summary_str = df_loso.to_string(index=False)

    # Write markdown report
    report = f"""# Stage 51 Report — Source-Held-Out Residual Transport + Measurement-Bias Invariance

**Date:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}
**Stage:** 51
**Verdict:** `{verdict}`

---

## 0. Governance

| Reference | R² | SSE | Status |
|---|---|---|---|
| Stage 41 (Validated Champion) | {STAGE41_CHAMPION['r2']:.6f} | {STAGE41_CHAMPION['sse']:.4f} | VALIDATED_ZERO_SHOT_BASELINE |
| Stage 47 (Provisional Reference) | {STAGE47_WORKING_CHAMPION['r2']:.6f} | {STAGE47_WORKING_CHAMPION['sse']:.4f} | CURRENT_PROVISIONAL_CHAMPION |
| Stage 48 | {STAGE48_AUDIT_REFERENCE['r2']:.6f} | {STAGE48_AUDIT_REFERENCE['sse']:.4f} | NO_IMPROVEMENT |
| Stage 49 | {STAGE49_AUDIT_REFERENCE['r2']:.6f} | {STAGE49_AUDIT_REFERENCE['sse']:.4f} | NO_IMPROVEMENT |
| Stage 50 | {STAGE50_AUDIT_REFERENCE['r2']:.6f} | {STAGE50_AUDIT_REFERENCE['sse']:.4f} | NO_IMPROVEMENT |

**Target:** R² > {TARGET_R2:.6f}, SSE < {TARGET_SSE:.4f}
**Benchmark:** N = {BENCHMARK_N}, {BENCHMARK_N_COMPLEXES} complexes, SST = {BENCHMARK_SST}

---

## 1. Scientific Objective

Stage 51 asked:

> Can a transport rule learned **exclusively** from repeated source-held-out
> experiments (leave-one-source-out pseudo-benchmarks) inside the development
> pool generalize to the completely untouched frozen benchmark?

**Key hypothesis:** Stage 48–50 established that amplitude mismatch
(β_dev ≈ 1.8–2.5 vs β_bm ≈ 0.25) cannot be explained by structural
descriptors (Stage 49) or observable domain shift (Stage 50). Stage 51
tests whether simulating the scenario of "one source is fully unseen" provides
a more representative calibration target.

---

## 2. Source Group Analysis

- **Source column used:** `{src_summary.get('source_col_used', 'N/A')}`
- **Distinct sources in development pool:** {src_summary.get('n_distinct_sources', 'N/A')}
- **Usable sources (≥20 mutations):** {src_summary.get('n_usable_sources', 'N/A')}
- **Feasibility:** {src_summary.get('feasibility', 'N/A')}

Source sizes:
{json.dumps(src_summary.get('source_sizes', {}), indent=2)}

---

## 3. Pre-Registered Candidates (9 total)

| ID | Name | Amplitude Selection |
|---|---|---|
| A | Stage41_Baseline | None |
| B | Sign_Only_Transport | Grid search LOSO |
| C | Clipped_Linear_Transport | Grid search LOSO |
| D | Isotonic_Calibrated_Transport | Isotonic regression |
| E | Rank_Normalized_Transport | Grid search LOSO |
| F | Median_Amplitude_Transport | Median ratio |
| G | Robust_Huber_Transport | Huber regression |
| H | Stage47_Direct_Application | Frozen Stage 47 |
| I | Conservative_Sign_Shrinkage | Consistency-gated |

**Stopping rule:** Best candidate must improve Stage41 LOSO-SSE by ≥0.5%.

---

## 4. LOSO Evaluation Results

```
{loso_summary_str}
```

**Decision:** `{decision}`
**Winner:** Candidate [{winner_id}], type=`{winner_type}`
**Reason:** {selection.get('reason', 'N/A')}

---

## 5. Amplitude Stability Audit

| Statistic | Value |
|---|---|
| β_opt mean (held-out sources) | {amp_audit['beta_opt_heldout_stats']['mean']:+.4f} |
| β_opt std (held-out sources)  | {amp_audit['beta_opt_heldout_stats']['std']:.4f} |
| β_opt median (held-out sources) | {amp_audit['beta_opt_heldout_stats']['median']:+.4f} |
| β_opt mean (training portions) | {amp_audit['beta_opt_training_stats']['mean']:+.4f} |

**Key finding:** {amp_audit.get('key_finding', 'N/A')}

---

## 6. LOCO Stability (Development Pool)

- Total complexes: {loco.get('n_complexes', 'N/A')}
- Total delta SSE (S51 - S41): {loco.get('total_loco_delta_sse', 0):+.4f}
- Fraction of complexes improved: {loco.get('frac_complexes_improved', 0):.3f}
- Sign consistent: {loco.get('sign_consistent', False)}

---

## 7. Frozen Benchmark Results

| Metric | Stage 41 | Stage 47 | Stage 51 |
|---|---|---|---|
| Capital R² | {m41['r2']:.6f} | {m47['r2']:.6f} | {m51['r2']:.6f} |
| SSE | {m41['sse']:.4f} | {m47['sse']:.4f} | {m51['sse']:.4f} |
| MAE | {m41['mae']:.4f} | {m47['mae']:.4f} | {m51['mae']:.4f} |
| Pearson r | {m41['pearson_r']:.4f} | {m47['pearson_r']:.4f} | {m51['pearson_r']:.4f} |

**ΔR² vs Stage 41:** {delta_r2_vs_41:+.6f}
**ΔSSE vs Stage 41:** {delta_sse_vs_41:+.4f}
**ΔR² vs Stage 47:** {delta_r2_vs_47:+.6f}
**ΔSSE vs Stage 47:** {delta_sse_vs_47:+.4f}

---

## 8. Statistical Validation

| Test | Result |
|---|---|
| Beats Stage 41 numerically | {beats_s41} |
| Beats Stage 47 numerically | {beats_s47} |
| Mutation bootstrap 95% CI (ΔR² vs S41) | [{ci95_vs_41[0]:+.6f}, {ci95_vs_41[1]:+.6f}] |
| CI excludes zero (vs S41) | {stats['mutation_bootstrap']['ci95_excludes_zero_vs_s41']} |
| Permutation p-value | {p_perm:.4f} |
| **Statistically Validated** | **{stat_valid}** |

---

## 9. Leakage Audit

Overall audit: `{'PASSED' if leakage.get('overall_audit_passed') else 'WARNINGS'}`

---

## 10. Verdict & Governance Update

**Stage 51 Verdict: `{verdict}`**

- Stage 41 Validated Champion: R² = {STAGE41_CHAMPION['r2']:.6f} — **RETAINED**
- Stage 47 Provisional Reference: R² = {STAGE47_WORKING_CHAMPION['r2']:.6f} — **RETAINED**
- Stage 51: R² = {m51['r2']:.6f} — **{verdict}**
"""

    out_md = STAGE51_RESULTS_DIR / "STAGE51_REPORT.md"
    with open(out_md, "w") as f:
        f.write(report)

    # JSON result
    full_result = {
        "executive_summary": {
            "stage": 51,
            "verdict": verdict,
            "decision": decision,
            "winner_candidate_id": winner_id,
            "winner_type": winner_type,
            "beats_stage41": beats_s41,
            "beats_stage47": beats_s47,
            "statistically_validated": stat_valid,
            "provisional_champion_retained": f"Stage 47 (R2 = {STAGE47_WORKING_CHAMPION['r2']:.6f})",
            "validated_baseline_retained": f"Stage 41 (R2 = {STAGE41_CHAMPION['r2']:.6f})"
        },
        "benchmark_metrics": {
            "n_mutations": BENCHMARK_N,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "benchmark_sst": BENCHMARK_SST,
            "stage51": m51,
            "stage41": m41,
            "stage47": m47,
            "deltas_vs_stage41": bm_metrics["deltas_vs_stage41"],
            "deltas_vs_stage47": bm_metrics["deltas_vs_stage47"]
        },
        "loso_summary": df_loso.to_dict(orient="records"),
        "amplitude_audit": amp_audit,
        "loco_stability": loco,
        "statistics": stats,
        "leakage_audit_passed": leakage.get("overall_audit_passed"),
        "governance": {
            "stage41_status": "VALIDATED_ZERO_SHOT_BASELINE_CHAMPION",
            "stage47_status": "CURRENT_WORKING_PROVISIONAL_CHAMPION",
            "stage51_status": verdict
        }
    }

    out_json = STAGE51_RESULTS_DIR / "STAGE51_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(full_result, f, indent=2)

    # Text summary
    txt = f"""STAGE 51 RESULT SUMMARY
=======================
Verdict:          {verdict}
Decision:         {decision}
Winner:           [{winner_id}] {winner_type}

BENCHMARK RESULTS (N={BENCHMARK_N}, SST={BENCHMARK_SST})
  Stage 51 R²:    {m51['r2']:.6f}
  Stage 51 SSE:   {m51['sse']:.4f}
  Stage 51 MAE:   {m51['mae']:.4f}

  Delta R² vs Stage 41:  {delta_r2_vs_41:+.6f}
  Delta SSE vs Stage 41: {delta_sse_vs_41:+.4f}
  Delta R² vs Stage 47:  {delta_r2_vs_47:+.6f}
  Delta SSE vs Stage 47: {delta_sse_vs_47:+.4f}

  Beats Stage 41: {beats_s41}
  Beats Stage 47: {beats_s47}

STATISTICS
  Bootstrap 95% CI (ΔR² vs S41): [{ci95_vs_41[0]:+.6f}, {ci95_vs_41[1]:+.6f}]
  Permutation p-value: {p_perm:.4f}
  Statistically validated: {stat_valid}

GOVERNANCE
  Stage 41 (Validated Champion): R² = {STAGE41_CHAMPION['r2']:.6f} — RETAINED
  Stage 47 (Provisional):        R² = {STAGE47_WORKING_CHAMPION['r2']:.6f} — RETAINED
  Stage 51:                      R² = {m51['r2']:.6f} — {verdict}
"""

    out_txt = STAGE51_RESULTS_DIR / "STAGE51_RESULT.txt"
    with open(out_txt, "w") as f:
        f.write(txt)

    print(txt)
    print(f"[OK] Report saved to: {out_md}")
    print(f"[OK] JSON result saved to: {out_json}")
    print(f"[OK] Text summary saved to: {out_txt}")
    print("=" * 80)
    return full_result


if __name__ == "__main__":
    run_generate_report()
