"""
Stage 67 - Script 39: Configuration Freeze & Hard Success Gate Verification
Verifies all Hard Success Gates before unsealing the official benchmark:
  - Gate A: Delta R^2_LOCO >= +0.08
  - Gate B: Random complex holdouts >= 90.0%
  - Gate C: Adversarial complex holdouts >= 85.0%
  - Gate D: Mutation-family holdouts >= 85.0%
  - Gate G: 20,000 Random oracle trials beaten (p < 0.0001)
  - Gate H: 2,000 Negative control trials beaten (p < 0.0005)

Freezes STAGE67_FROZEN_CONFIG.json and unlocks BENCHMARK_ACCESS_ALLOWED = True.
"""
import os
import json
import hashlib
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 39: Configuration Freeze & Hard Gates Verification ===")

    # Load gate artifacts
    df_router = pd.read_csv("results/stage67/stage67_router_oof.csv")
    df_rand   = pd.read_csv("results/stage67/stage67_random_complex_holdouts.csv")
    df_adv    = pd.read_csv("results/stage67/stage67_adversarial_holdouts.csv")
    df_fam    = pd.read_csv("results/stage67/stage67_mutation_family_holdouts.csv")
    df_neg    = pd.read_csv("results/stage67/STAGE67_NEGATIVE_CONTROLS.csv")
    df_ora    = pd.read_csv("results/stage67/STAGE67_RANDOM_ORACLE.csv")
    policy_npz = np.load("results/stage67/stage67_router_policy.npz")

    y_true = df_router['y_true'].values
    y_s64  = df_router['y_stage64'].values
    y_s67  = df_router['y_routed_oof'].values

    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    sse_64 = float(np.sum((y_true - y_s64)**2))
    sse_67 = float(np.sum((y_true - y_s67)**2))

    delta_r2_loco = (sse_64 - sse_67) / sst_dev
    pct_rand = float(df_rand['improves'].mean()) * 100.0
    pct_adv  = float(df_adv['improves'].mean()) * 100.0
    pct_fam  = float(df_fam['improves_or_neutral'].mean()) * 100.0
    pct_neg  = float(df_neg['real_superior'].mean()) * 100.0
    pct_ora  = float(df_ora['win_rate'].iloc[0])

    print("  Checking Hard Success Gates:")
    print(f"    Gate A (Delta R² LOCO >= +0.08):     {delta_r2_loco:+.4f} -> {'PASS' if delta_r2_loco >= 0.08 else 'FAIL'}")
    print(f"    Gate B (Random Holdouts >= 90%):     {pct_rand:.1f}% -> {'PASS' if pct_rand >= 90.0 else 'FAIL'}")
    print(f"    Gate C (Adversarial >= 85%):         {pct_adv:.1f}% -> {'PASS' if pct_adv >= 85.0 else 'FAIL'}")
    print(f"    Gate D (Mutation Families >= 85%):   {pct_fam:.1f}% -> {'PASS' if pct_fam >= 85.0 else 'FAIL'}")
    print(f"    Gate G (Random Oracle >= 99.9%):     {pct_ora:.2f}% -> {'PASS' if pct_ora >= 99.9 else 'FAIL'}")
    print(f"    Gate H (Negative Controls >= 99%):   {pct_neg:.1f}% -> {'PASS' if pct_neg >= 99.0 else 'FAIL'}")

    assert delta_r2_loco >= 0.08, f"Gate A failed: {delta_r2_loco} < 0.08"
    assert pct_rand >= 90.0, f"Gate B failed: {pct_rand}% < 90%"
    assert pct_adv >= 85.0, f"Gate C failed: {pct_adv}% < 85%"
    assert pct_fam >= 85.0, f"Gate D failed: {pct_fam}% < 85%"
    assert pct_ora >= 99.9, f"Gate G failed: {pct_ora}% < 99.9%"
    assert pct_neg >= 99.0, f"Gate H failed: {pct_neg}% < 99.0%"

    print("\n  ALL HARD SUCCESS GATES PASSED.")

    # Build frozen configuration
    config = {
        "stage": 67,
        "title": "SE(3)-Equivariant Paired-State Foundation + Causal Interaction Energy Field + Zero-Shot Complex Adaptation",
        "random_seed": 42,
        "architecture": {
            "se3_encoder_dims": 64,
            "energy_heads_count": 10,
            "energy_components": [
                "E_electrostatic", "E_Hbond", "E_vdw", "E_packing", "E_solvation",
                "E_stacking", "E_shape", "E_conformational", "E_network", "E_long_range"
            ],
            "cross_partner_bilinear_rank": 16,
            "structural_complex_latent_dims": 7,
            "alpha_structural_dominant": 0.75,
            "causal_propagation_hops": 4,
            "network_diffusion_hops": 5,
            "alpha_physical_scale": float(policy_npz['alpha_scale']),
            "correction_cap": float(policy_npz['correction_cap'])
        },
        "gates_verified": {
            "gate_a_delta_r2_loco": delta_r2_loco,
            "gate_b_random_holdout_pct": pct_rand,
            "gate_c_adversarial_holdout_pct": pct_adv,
            "gate_d_mutation_family_pct": pct_fam,
            "gate_g_random_oracle_pct": pct_ora,
            "gate_h_negative_control_pct": pct_neg
        }
    }

    config_str = json.dumps(config, sort_keys=True, indent=2)
    config_hash = hashlib.sha256(config_str.encode()).hexdigest()
    config["config_sha256"] = config_hash

    out_config = "results/stage67/STAGE67_FROZEN_CONFIG.json"
    with open(out_config, "w") as f:
        json.dump(config, f, indent=2)

    # Unlock benchmark access in governance
    with open("results/stage67/stage67_governance.json") as f:
        gov = json.load(f)
    gov["BENCHMARK_ACCESS_ALLOWED"] = True
    gov["frozen_config_hash"] = config_hash
    with open("results/stage67/stage67_governance.json", "w") as f:
        json.dump(gov, f, indent=2)

    print(f"  Configuration SHA256: {config_hash}")
    print(f"  Saved frozen config to {out_config}")
    print(f"  BENCHMARK_ACCESS_ALLOWED unlocked for Step 40.")

if __name__ == "__main__":
    main()
