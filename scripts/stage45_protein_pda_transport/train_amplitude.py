"""
Stage 45 - Step 07: Train Bounded Amplitude Model
Fits the saturating amplitude function:
  amplitude(u) = u / (1 + gamma * u)
strictly on training OOF folds using protein mutations.
Outputs results/stage45/stage45_amplitude_model.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45.amplitude import BoundedAmplitudeModel

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_train_amplitude():
    print("=" * 70)
    print("STAGE 45 - STEP 07: TRAIN BOUNDED AMPLITUDE MODEL")
    print("=" * 70)

    res_data = np.load(OUTPUT_DIR / "stage45_oof_residuals.npz")
    e41_oof = res_data["e41_oof"]
    c_pda_oof = res_data["c_pda_5fold"]
    is_prot = res_data["is_protein_oof"]

    # Use protein mutations only
    abs_c = np.abs(c_pda_oof[is_prot])
    abs_e = np.abs(e41_oof[is_prot])

    amp_model = BoundedAmplitudeModel(max_amplitude=2.0)
    amp_model.fit(abs_c, abs_e)
    print(f"Learned Amplitude Parameter gamma: {amp_model.gamma:.4f}")

    # Test transformation on key quantiles
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    u_vals = np.quantile(abs_c, quantiles)
    amp_vals = amp_model.transform(u_vals)

    table = []
    for q, u, a in zip(quantiles, u_vals, amp_vals):
        table.append({
            "quantile": q,
            "raw_abs_c_pda": round(float(u), 4),
            "saturated_amplitude": round(float(a), 4),
            "damping_ratio": round(float(a / u if u > 0 else 1.0), 4),
        })

    df_amp = pd.DataFrame(table)
    print(df_amp.to_string())

    out_json = OUTPUT_DIR / "stage45_amplitude_model.json"
    with open(out_json, "w") as f:
        json.dump({
            "gamma": amp_model.gamma,
            "max_amplitude": amp_model.max_amplitude,
            "quantile_dampening": table,
        }, f, indent=2)
    print(f"Saved amplitude model parameters to {out_json}")

    return amp_model

if __name__ == "__main__":
    run_train_amplitude()
