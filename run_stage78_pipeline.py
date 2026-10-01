"""
Root-level Master Pipeline Runner for Stage 78 Clean-Room Evaluation.
Delegates to scripts/stage78_clean_room/run_stage78_pipeline.py
"""
import os
import sys
import subprocess

if __name__ == "__main__":
    script_path = os.path.join("scripts", "stage78_clean_room", "run_stage78_pipeline.py")
    res = subprocess.run([sys.executable, script_path])
    sys.exit(res.returncode)
