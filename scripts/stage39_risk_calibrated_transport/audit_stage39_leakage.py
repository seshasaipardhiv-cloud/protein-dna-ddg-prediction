"""
Stage 39: Leakage & Integrity Audit
====================================
Verifies strict benchmark isolation and zero label leakage.
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step02_build_oof_residuals, step_leakage_and_audit
)


def main():
    data = step02_build_oof_residuals()
    config_path = ROOT / 'results/stage39/STAGE39_FROZEN_CONFIG.json'
    config = json.load(open(config_path)) if config_path.exists() else {}
    step_leakage_and_audit(data, config)
    print("Leakage audit completed successfully.")


if __name__ == '__main__':
    main()
