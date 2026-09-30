"""
Stage 39 — Step 02: Build Strict Stage 36 OOF Residuals
=======================================================
Constructs strict OOF Stage 36 predictions and residual targets:
    r36 = y_true - y36_oof
and builds primary feature matrices for train and benchmark.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import step02_build_oof_residuals


def main():
    data = step02_build_oof_residuals()
    print("Stage 36 OOF residuals constructed successfully.")


if __name__ == '__main__':
    main()
