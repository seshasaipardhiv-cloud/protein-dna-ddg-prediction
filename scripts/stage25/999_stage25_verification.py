"""
999_stage25_verification.py
Stage 25 Script 999: Master Verification Runner for Stage 25
"""

import sys
import importlib.util
from pathlib import Path

def main():
    s020_path = Path(__file__).parent / "020_stage25_verification.py"
    spec = importlib.util.spec_from_file_location("s020", s020_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.run_all_gates()

if __name__ == "__main__":
    main()
