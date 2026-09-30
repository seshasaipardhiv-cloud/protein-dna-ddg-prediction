"""
Stage 51 - Step 12: Freeze Configuration
Freezes the Stage 51 winner configuration before any benchmark access.

If decision == STOP:
  - Records NO_IMPROVEMENT without touching benchmark
  - Sets BENCHMARK_FROZEN = false (no benchmark access needed)

If decision == PROCEED:
  - Records winner config
  - Sets BENCHMARK_FROZEN = true (authorizes benchmark access in Step 13)

Outputs:
  - results/stage51/STAGE51_FROZEN_CONFIG.json
"""

import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import (
    STAGE51_RESULTS_DIR, STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION,
    TARGET_R2, TARGET_SSE, BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST
)


def run_freeze_config():
    print("=" * 80)
    print("STAGE 51 - STEP 12: FREEZE CONFIGURATION")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load candidate selection
    with open(STAGE51_RESULTS_DIR / "stage51_candidate_selection.json") as f:
        selection = json.load(f)

    # Load LOSO summary
    df_loso = pd.read_csv(STAGE51_RESULTS_DIR / "stage51_loso_summary.csv")

    # Load group-CV result
    with open(STAGE51_RESULTS_DIR / "stage51_group_cv.json") as f:
        group_cv = json.load(f)

    # Load LOCO stability
    with open(STAGE51_RESULTS_DIR / "stage51_loco_stability.json") as f:
        loco = json.load(f)

    decision     = selection["decision"]
    winner_id    = selection["winner_candidate_id"]
    winner_params = selection.get("full_fit_params") or {}
    reason       = selection["reason"]

    benchmark_frozen = (decision == "PROCEED")

    # Compute configuration hash for audit trail
    config_str = json.dumps({
        "winner_id": winner_id,
        "winner_params": winner_params,
        "decision": decision
    }, sort_keys=True)
    config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:16]

    frozen_config = {
        "stage": 51,
        "freeze_timestamp": datetime.utcnow().isoformat() + "Z",
        "config_hash": config_hash,
        "BENCHMARK_FROZEN": benchmark_frozen,
        "decision": decision,
        "reason": reason,
        "winner_candidate_id": winner_id,
        "winner_params": winner_params,
        "benchmark_constants": {
            "n": BENCHMARK_N,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "sst": BENCHMARK_SST
        },
        "targets": {
            "r2_to_beat": TARGET_R2,
            "sse_to_beat": TARGET_SSE
        },
        "governance": {
            "stage41_validated_champion": STAGE41_CHAMPION,
            "stage47_provisional_champion": STAGE47_WORKING_CHAMPION
        },
        "dev_cv_evidence": {
            "loso_summary": df_loso.to_dict(orient="records"),
            "group_cv_mean_delta_sse": group_cv.get("mean_delta_sse_vs_s41"),
            "group_cv_frac_improved": group_cv.get("frac_folds_improved"),
            "loco_total_delta_sse": loco.get("total_loco_delta_sse"),
            "loco_frac_complexes_improved": loco.get("frac_complexes_improved")
        }
    }

    out_json = STAGE51_RESULTS_DIR / "STAGE51_FROZEN_CONFIG.json"
    with open(out_json, "w") as f:
        json.dump(frozen_config, f, indent=2)

    print(f"Decision:           {decision}")
    print(f"Winner:             [{winner_id}] {winner_params}")
    print(f"BENCHMARK_FROZEN:   {benchmark_frozen}")
    print(f"Config hash:        {config_hash}")
    print(f"\n[OK] Frozen config saved to: {out_json}")

    if benchmark_frozen:
        print(f"\n>>> BENCHMARK ACCESS AUTHORIZED for Step 13. <<<")
        print(f">>> Only the pre-registered winner [{winner_id}] may be evaluated. <<<")
    else:
        print(f"\n>>> NO BENCHMARK ACCESS. Stage 51 = NO_IMPROVEMENT. <<<")
        print(f">>> Proceeding directly to Step 14 (statistics) without benchmark eval. <<<")

    print("=" * 80)
    return frozen_config


if __name__ == "__main__":
    run_freeze_config()
