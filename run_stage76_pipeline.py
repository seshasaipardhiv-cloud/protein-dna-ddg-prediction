"""
Top-level Pipeline Runner for Stage 76
"""
import sys
import os

if __name__ == "__main__":
    runner = os.path.join("scripts", "stage76_counterfactual_mechanism_graph", "run_stage76_pipeline.py")
    os.system(f"{sys.executable} {runner}")
