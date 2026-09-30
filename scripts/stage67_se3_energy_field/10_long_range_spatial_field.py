"""
Stage 67 - Script 10: Long-Range Spatial Field
Constructs smooth radial electrostatic and dielectric potential fields:
  Phi(r) = sum_k w_k exp(-gamma_k (r - r_k)^2)
Models far-field perturbations on DNA groove geometry and backbone phosphate shielding.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 10: Long-Range Spatial Potential Field ===")

    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")

    dist_tr = phys_tr['Min_DNA_Distance_A'].fillna(5.0).values
    dist_bm = phys_bm['Min_DNA_Distance_A'].fillna(5.0).values

    elec_tr = phys_tr['Delta_Elec_Energy'].fillna(0.0).values
    elec_bm = phys_bm['Delta_Elec_Energy'].fillna(0.0).values

    vdw_tr = phys_tr['Delta_vdW_Energy'].fillna(0.0).values
    vdw_bm = phys_bm['Delta_vdW_Energy'].fillna(0.0).values

    charge_tr = phys_tr['Delta_Charge'].fillna(0.0).values
    charge_bm = phys_bm['Delta_Charge'].fillna(0.0).values

    # Multi-cutoff Coulombic screening fields: 1 / (eps * r) with distance-dependent dielectric eps(r) = 4 * r
    r_tr_safe = np.maximum(dist_tr, 1.5)
    r_bm_safe = np.maximum(dist_bm, 1.5)

    coulomb_screened_tr = charge_tr / (4.0 * (r_tr_safe ** 2))
    coulomb_screened_bm = charge_bm / (4.0 * (r_bm_safe ** 2))

    # Far-field Debye-Huckel potentials: (1/r) * exp(-kappa * r) for ionic strength 0.15M (kappa approx 0.127 A^-1)
    kappa = 0.127
    debye_tr = (charge_tr / r_tr_safe) * np.exp(-kappa * r_tr_safe)
    debye_bm = (charge_bm / r_bm_safe) * np.exp(-kappa * r_bm_safe)

    # Multi-scale distance embeddings at 6 reference radii: [3, 6, 9, 12, 15, 20 A]
    radii = [3.0, 6.0, 9.0, 12.0, 15.0, 20.0]
    rbf_tr = np.column_stack([np.exp(-0.1 * ((dist_tr - r0) ** 2)) for r0 in radii])
    rbf_bm = np.column_stack([np.exp(-0.1 * ((dist_bm - r0) ** 2)) for r0 in radii])

    # Assemble long-range field tensor (16 dims)
    F_tr = np.column_stack([
        rbf_tr,
        coulomb_screened_tr,
        debye_tr,
        elec_tr / (r_tr_safe ** 2),
        vdw_tr / (r_tr_safe ** 6), # Far-field dispersive decay
        phys_tr[['RIN_Closeness', 'RSA_complex', 'RSA_free', 'Delta_ASA_binding', 'DNA_IsDoubleStranded', 'Raw_Severe_Clashes']].fillna(0.0).values
    ])

    F_bm = np.column_stack([
        rbf_bm,
        coulomb_screened_bm,
        debye_bm,
        elec_bm / (r_bm_safe ** 2),
        vdw_bm / (r_bm_safe ** 6),
        phys_bm[['RIN_Closeness', 'RSA_complex', 'RSA_free', 'Delta_ASA_binding', 'DNA_IsDoubleStranded', 'Raw_Severe_Clashes']].fillna(0.0).values
    ])

    scaler = StandardScaler()
    F_tr_s = scaler.fit_transform(F_tr)
    F_bm_s = scaler.transform(F_bm)

    out_path = "results/stage67/stage67_long_range_field.npz"
    np.savez_compressed(
        out_path,
        field_dev=F_tr_s,
        field_bm=F_bm_s
    )

    print(f"  Long-Range Potential Field: {F_tr_s.shape} (dev), {F_bm_s.shape} (bench)")
    print(f"  Saved long-range spatial field to {out_path}")

if __name__ == "__main__":
    main()
