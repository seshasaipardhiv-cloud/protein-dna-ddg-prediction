"""
Stage 48 - Step 01: Freeze Stage 47 Baseline & Establish Champion Governance
Verifies exact parity of:
  - Validated Champion: Stage 41 (R2 = 0.278143, SSE = 1042.3707)
  - Historical Provisional Reference: Stage 46 (R2 = 0.280347, SSE = 1039.1880)
  - Current Working Provisional Champion: Stage 47 (R2 = 0.280716, SSE = 1038.6539)
Audits forensic requirements:
  A. Stage 46 beta benchmark-tuning avoidance
  B. Truly nested model selection on development data only
  C. Forensic placebo interpretation audit
  D. Separation of mechanism discovery from amplitude calibration
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import (
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE46_HISTORICAL_REFERENCE,
    STAGE47_WORKING_CHAMPION,
    TARGET_R2,
    TARGET_SSE,
    compute_metrics,
    STAGE48_RESULTS_DIR
)

def run_freeze_stage47_baseline():
    print("=" * 80)
    print("STAGE 48 - STEP 01: FREEZE STAGE 47 BASELINE & ESTABLISH CHAMPION GOVERNANCE")
    print("=" * 80)

    STAGE48_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify Stage 41 Baseline Champion
    s41_path = PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv"
    if not s41_path.exists():
        raise FileNotFoundError(f"Missing Stage 41 predictions: {s41_path}")
    df_s41 = pd.read_csv(s41_path)
    assert len(df_s41) == BENCHMARK_N, f"Stage 41 length mismatch: {len(df_s41)} vs {BENCHMARK_N}"
    
    m41 = compute_metrics(df_s41["y_true"].values, df_s41["y_stage41"].values)
    print(f"\n[Stage 41 Validated Baseline Champion]")
    print(f"  SSE:       {m41['sse']:.4f} (Expected: {STAGE41_CHAMPION['sse']:.4f})")
    print(f"  Capital R2:{m41['r2']:.6f} (Expected: {STAGE41_CHAMPION['r2']:.6f})")
    print(f"  MAE:       {m41['mae']:.4f}")
    print(f"  RMSE:      {m41['rmse']:.4f}")
    print(f"  Pearson r: {m41['pearson_r']:.4f}")
    assert np.isclose(m41["sse"], STAGE41_CHAMPION["sse"], atol=1e-3), "Stage 41 SSE mismatch"
    assert np.isclose(m41["r2"], STAGE41_CHAMPION["r2"], atol=1e-5), "Stage 41 R2 mismatch"

    # 2. Verify Stage 46 Historical Provisional Reference
    s46_path = PROJECT_ROOT / "results" / "stage46" / "STAGE46_PREDICTIONS.csv"
    if not s46_path.exists():
        raise FileNotFoundError(f"Missing Stage 46 predictions: {s46_path}")
    df_s46 = pd.read_csv(s46_path)
    assert len(df_s46) == BENCHMARK_N, f"Stage 46 length mismatch: {len(df_s46)} vs {BENCHMARK_N}"
    
    m46 = compute_metrics(df_s46["y_true"].values, df_s46["y_stage46"].values)
    print(f"\n[Stage 46 Historical Provisional Reference]")
    print(f"  SSE:       {m46['sse']:.4f} (Expected: {STAGE46_HISTORICAL_REFERENCE['sse']:.4f})")
    print(f"  Capital R2:{m46['r2']:.6f} (Expected: {STAGE46_HISTORICAL_REFERENCE['r2']:.6f})")
    print(f"  MAE:       {m46['mae']:.4f}")
    print(f"  RMSE:      {m46['rmse']:.4f}")
    print(f"  Pearson r: {m46['pearson_r']:.4f}")
    assert np.isclose(m46["sse"], STAGE46_HISTORICAL_REFERENCE["sse"], atol=1e-3), "Stage 46 SSE mismatch"
    assert np.isclose(m46["r2"], STAGE46_HISTORICAL_REFERENCE["r2"], atol=1e-5), "Stage 46 R2 mismatch"

    # 3. Verify Stage 47 Working Provisional Champion
    s47_path = PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv"
    if not s47_path.exists():
        raise FileNotFoundError(f"Missing Stage 47 predictions: {s47_path}")
    df_s47 = pd.read_csv(s47_path)
    assert len(df_s47) == BENCHMARK_N, f"Stage 47 length mismatch: {len(df_s47)} vs {BENCHMARK_N}"
    
    m47 = compute_metrics(df_s47["y_true"].values, df_s47["y_stage47"].values)
    print(f"\n[Stage 47 Working Provisional Champion]")
    print(f"  SSE:       {m47['sse']:.4f} (Expected: {STAGE47_WORKING_CHAMPION['sse']:.4f})")
    print(f"  Capital R2:{m47['r2']:.6f} (Expected: {STAGE47_WORKING_CHAMPION['r2']:.6f})")
    print(f"  MAE:       {m47['mae']:.4f}")
    print(f"  RMSE:      {m47['rmse']:.4f}")
    print(f"  Pearson r: {m47['pearson_r']:.4f}")
    assert np.isclose(m47["sse"], STAGE47_WORKING_CHAMPION["sse"], atol=1e-3), "Stage 47 SSE mismatch"
    assert np.isclose(m47["r2"], STAGE47_WORKING_CHAMPION["r2"], atol=1e-5), "Stage 47 R2 mismatch"

    delta_sse_47_41 = m47["sse"] - m41["sse"]
    delta_r2_47_41 = m47["r2"] - m41["r2"]
    delta_sse_47_46 = m47["sse"] - m46["sse"]
    delta_r2_47_46 = m47["r2"] - m46["r2"]
    print(f"\n[Performance Deltas]")
    print(f"  Stage 47 vs Stage 41: Delta SSE = {delta_sse_47_41:+.4f}, Delta R2 = {delta_r2_47_41:+.6f}")
    print(f"  Stage 47 vs Stage 46: Delta SSE = {delta_sse_47_46:+.4f}, Delta R2 = {delta_r2_47_46:+.6f}")

    # Forensic audit checklist confirmation
    forensic_audit = {
        "A_beta_selection_correction": (
            "Stage 46 beta (0.25) was benchmark-derived (beta*_OOF=0.8271 vs beta*_BM=0.2532). "
            "Stage 48 strictly forbids any benchmark-derived beta. All shrinkage/beta parameters "
            "must be determined exclusively within nested GroupKFold on development data."
        ),
        "B_nested_model_selection": (
            "Stage 47 tested multiple variants on the benchmark post-hoc (e.g. ON-only R2=0.281601). "
            "Stage 48 pre-registers ONE candidate pipeline chosen exclusively on non-benchmark data."
        ),
        "C_placebo_interpretation": (
            "Do not label nulls 'collapsed' merely because delta_SSE > 0 or p is small. "
            "Distinguish nulls that destroy candidate signal vs preserve correlated signal vs expose confounding."
        ),
        "D_mechanism_vs_amplitude": (
            "Investigate whether contact mechanism transfers across unseen complexes, and calibrate amplitude "
            "using target-free training-fold features rather than benchmark adjustments."
        )
    }

    freeze_summary = {
        "stage": 48,
        "title": "PRE-REGISTERED CONTACT TRANSPORT + STRICT MODEL-SELECTION AUDIT",
        "governance": {
            "validated_baseline_champion": STAGE41_CHAMPION,
            "historical_provisional_reference": STAGE46_HISTORICAL_REFERENCE,
            "current_working_provisional_champion": STAGE47_WORKING_CHAMPION,
            "target_to_beat": {
                "capital_r2": TARGET_R2,
                "sse": TARGET_SSE
            }
        },
        "verified_metrics": {
            "stage41": m41,
            "stage46": m46,
            "stage47": m47,
            "deltas_47_vs_41": {
                "delta_sse": delta_sse_47_41,
                "delta_r2": delta_r2_47_41
            },
            "deltas_47_vs_46": {
                "delta_sse": delta_sse_47_46,
                "delta_r2": delta_r2_47_46
            }
        },
        "forensic_audit_rules": forensic_audit
    }

    out_file = STAGE48_RESULTS_DIR / "stage48_baseline_freeze.json"
    with open(out_file, "w") as f:
        json.dump(freeze_summary, f, indent=2)

    print(f"\n[OK] Champion governance and Stage 47 baseline successfully verified and frozen in:")
    print(f"     {out_file}")
    print("=" * 80)

if __name__ == "__main__":
    run_freeze_stage47_baseline()
