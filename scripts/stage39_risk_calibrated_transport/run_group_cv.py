"""
Stage 39 — Step 08: Run Nested GroupKFold and Learning Curve
============================================================
Runs nested 5-fold PDB GroupKFold and training size learning curve.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step02_build_oof_residuals, step08_training_size_analysis
)


def main():
    data = step02_build_oof_residuals()
    df_size = step08_training_size_analysis(data)
    print("GroupKFold training size evaluation completed successfully.")


if __name__ == '__main__':
    main()
