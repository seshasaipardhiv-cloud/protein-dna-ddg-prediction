"""
Top-level Pipeline Runner for Stage 74
"""
import sys
import os

if __name__ == "__main__":
    runner = os.path.join("scripts", "stage74_transductive_relative_error_field", "run_stage74_pipeline.py")
    os.system(f"{sys.executable} {runner}")
