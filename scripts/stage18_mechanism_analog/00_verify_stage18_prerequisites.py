"""
Stage 18 - Step 00: Verify Prerequisites & Directory Structure
=============================================================
Per Stage 18 Requirement:
  Verifies python environment, imports, dependencies, and initializes workspace directories.
"""

import os
import sys
import importlib

REQUIRED_PACKAGES = [
    "torch",
    "lightgbm",
    "xgboost",
    "sklearn",
    "scipy",
    "pandas",
    "numpy",
    "matplotlib"
]

REQUIRED_DIRS = [
    "scripts/stage18_mechanism_analog",
    "data/stage18",
    "models/stage18",
    "results/stage18",
    "results/stage18/base",
    "results/stage18/figures",
    "reports/stage18",
    "tests/stage18"
]


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 00: VERIFY PREREQUISITES & WORKSPACE DIRECTORIES")
    print("=" * 80)
    print(f"Python Executable: {sys.executable}")
    print(f"Python Version:    {sys.version.split()[0]}")

    missing_pkgs = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "unknown")
            print(f"  [OK] {pkg:<12} version: {version}")
        except ImportError as e:
            print(f"  [FAIL] {pkg:<12} Error: {e}")
            missing_pkgs.append(pkg)

    if missing_pkgs:
        raise RuntimeError(f"Missing required packages: {missing_pkgs}")

    print("\nEnsuring workspace directory tree...")
    for d in REQUIRED_DIRS:
        os.makedirs(d, exist_ok=True)
        print(f"  [DIR] {d}")

    print("\nPrerequisites verification successful.")
    print("=" * 80)


if __name__ == '__main__':
    main()
