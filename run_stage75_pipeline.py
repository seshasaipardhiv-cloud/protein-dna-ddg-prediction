"""
Top-level Pipeline Runner for Stage 75
"""
import sys
import os

if __name__ == "__main__":
    runner = os.path.join("scripts", "stage75_mechanism_conditional_residual_field", "run_stage75_pipeline.py")
    os.system(f"{sys.executable} {runner}")
