"""
Stage 56 — Step 21: Freeze configuration before benchmark access.
Creates STAGE56_FROZEN_CONFIG.json with SHA256 hash.
Sets benchmark_access_allowed = false until explicitly unlocked.
"""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

OUT = Path("results/stage56")

with open(OUT / "stage56_winner_config.json") as f:
    winner_cfg = json.load(f)

# Read candidate competition result
comp_df = __import__("pandas").read_csv(OUT / "stage56_candidate_competition.csv")
best_row = comp_df.loc[comp_df["delta_sse"].idxmin()]

FROZEN = {
    "stage": 56,
    "freeze_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "baseline_stage": 55,
    "baseline_r2":    0.2809133622992993,
    "baseline_sse":   1038.3695900621367,
    "sst":            1444.0118,

    # Model configuration
    "winner_candidate":     winner_cfg["winner_candidate"],
    "winner_cmax":          winner_cfg["winner_cmax"],
    "winner_delta_sse_dev": winner_cfg["winner_delta_sse"],

    # Signal weights
    "signal_weights": {
        "alpha_delta": 0.5,
        "beta_r":      0.3,
        "gamma_b":     0.2,
    },

    # Trust gate
    "trust_gate": "G_rel from relational_trust.csv",
    "kappa":      1.0,

    # Active fraction
    "selected_active_frac": winner_cfg.get("selected_active_frac", 0.05),
    "selected_n_active":    winner_cfg.get("selected_n_active", 59),

    # LOO centering
    "loo_centering": True,
    "min_complex_size_for_usable": 3,

    # Data sources
    "stage55_predictions": "results/stage55/STAGE55_PREDICTIONS.csv",
    "stage55_oof_policy":  "results/stage55/stage55_oof_policy.csv",
    "features":            "results/stage55/stage55_features.npz",

    # Benchmark seal
    "benchmark_access_allowed": False,
}

config_str  = json.dumps(FROZEN, sort_keys=True)
config_hash = hashlib.sha256(config_str.encode()).hexdigest()
FROZEN["config_sha256"] = config_hash

out_path = OUT / "STAGE56_FROZEN_CONFIG.json"
with open(out_path, "w") as f:
    json.dump(FROZEN, f, indent=2)

# Also write the hash to a separate file for verification
with open(OUT / "stage56_config_hash.txt", "w") as f:
    f.write(config_hash + "\n")

print("=" * 70)
print("STAGE 56 — CONFIGURATION FREEZE")
print("=" * 70)
print(f"Freeze timestamp : {FROZEN['freeze_timestamp_utc']}")
print(f"Config SHA256    : {config_hash[:32]}...")
print(f"Winner candidate : {FROZEN['winner_candidate']}")
print(f"Winner Cmax      : {FROZEN['winner_cmax']}")
print(f"Active fraction  : {FROZEN['selected_active_frac']*100:.1f}%")
print(f"Benchmark sealed : YES (access_allowed=False)")
print(f"\nWritten → {out_path}")
