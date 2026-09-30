"""
Stage 26 - Step 02: Verify Stage 25 Negative Controls & Baseline Invariance
===========================================================================
Audits the reference Stage 25 negative controls and baseline metrics:
  - Working Champion (Model E / J): R² = 0.257947, SSE = 1071.5330
  - Strongest Ablation (Model D):   R² = 0.258043, SSE = 1071.3944
  - Negative controls:
      - Random invariant embedding (SSE ~ 1075.39)
      - Shuffled complex labels (SSE ~ 1073.03)
      - Shuffled residual targets (SSE ~ 1075.99)
      - Non-adversarial encoder (SSE ~ 1078.80)
  - Confirms baseline files exist and are uncorrupted.
"""

import os
import sys
import json
import pandas as pd
import numpy as np

def verify_stage25_controls():
    print("=" * 80)
    print("STAGE 26 - STEP 02: VERIFY STAGE 25 BASELINE CONTROLS & AUDIT")
    print("=" * 80)

    controls_path = "results/stage25/stage25_negative_controls.csv"
    assert os.path.exists(controls_path), f"Missing {controls_path}"

    df_ctrl = pd.read_csv(controls_path)
    print(f"Loaded Stage 25 negative controls ({len(df_ctrl)} entries):")
    for _, row in df_ctrl.iterrows():
        print(f"  [{row['control_id']:<15}] {row['description'][:40]:<40} : R²={row['r2']:.6f}, SSE={row['sse']:.4f}")

    # Verify real candidate
    real_cand = df_ctrl[df_ctrl['control_id'] == 'Real_Candidate'].iloc[0]
    assert np.isclose(real_cand['r2'], 0.257947, atol=1e-5), f"Mismatch in candidate R²: {real_cand['r2']}"
    assert np.isclose(real_cand['sse'], 1071.5330, atol=1e-2), f"Mismatch in candidate SSE: {real_cand['sse']}"

    # Verify negative controls failed (had higher SSE than champion)
    random_embed = df_ctrl[df_ctrl['control_id'] == 'Control_A'].iloc[0]
    assert random_embed['sse'] > real_cand['sse'], "Control A should have degraded SSE"

    shuffled_res = df_ctrl[df_ctrl['control_id'] == 'Control_C'].iloc[0]
    assert shuffled_res['sse'] > real_cand['sse'], "Control C should have degraded SSE"

    # Verify OOF embeddings existence
    oof_path = "data/stage25/stage25_oof_embeddings.npz"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    oof_data = np.load(oof_path)
    assert 'r_hat_oof' in oof_data and 'r_true' in oof_data
    assert len(oof_data['r_hat_oof']) == 850

    print("\nStage 25 negative controls and baseline artifacts successfully verified.")
    print("=" * 80)

if __name__ == '__main__':
    verify_stage25_controls()
