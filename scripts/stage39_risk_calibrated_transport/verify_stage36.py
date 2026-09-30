"""
Stage 39 — Step 01: Verify Stage 36 Reproduction
=================================================
Exact reproduction audit of Stage 36 candidate predictions.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import step01_reproduce_stage36


def main():
    bench_preds, y_true_bm, y35_bm, y36_bm = step01_reproduce_stage36()
    print("Stage 36 reproduction verification completed successfully.")


if __name__ == '__main__':
    main()
