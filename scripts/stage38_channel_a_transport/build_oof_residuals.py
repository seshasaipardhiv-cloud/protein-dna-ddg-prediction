"""
Stage 38 — Step 02: Build OOF Residuals
=======================================
Rebuilds and verifies Stage 35 OOF residuals and feature matrices.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import step02_rebuild_oof_residuals


def main():
    train_data = step02_rebuild_oof_residuals()
    print("OOF residuals rebuild completed successfully.")


if __name__ == '__main__':
    main()
