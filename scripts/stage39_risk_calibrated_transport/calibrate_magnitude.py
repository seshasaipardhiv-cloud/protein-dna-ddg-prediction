"""
Stage 39 — Step 04b: Calibrate Magnitude Models
===============================================
Evaluates monotonic isotonic and quantile binning calibration for residual magnitudes.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step02_build_oof_residuals, step04_train_magnitude
)


def main():
    data = step02_build_oof_residuals()
    mag_results, mag_oof, mag_bench = step04_train_magnitude(data)
    print("Magnitude calibration analysis completed successfully.")


if __name__ == '__main__':
    main()
