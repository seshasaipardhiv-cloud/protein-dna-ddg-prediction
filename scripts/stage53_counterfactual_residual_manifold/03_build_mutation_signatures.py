"""
Stage 53 - Step 03: Build Compact Mutation Signatures
Constructs target-free descriptors for:
  1. Chemistry manifold: charge, volume, hydropathy, polarity, aromaticity, donors, acceptors, pI, mw
  2. Geometry manifold: mmCSM graph distance shells (15 features), contact density, DNA distance, SASA, contact channels
  3. Mechanism manifold: H-bond disruption, lost/gained, polar/nonpolar contacts, electrostatic/vdW energy, clashes
Produces results/stage53/stage53_mutation_signatures.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, TRAINING_N, BENCHMARK_N
from src.models.stage35.feature_blocks import GRAPH_COLS


CHEM_COLS = [
    'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_polarity',
    'delta_aromatic', 'delta_donors', 'delta_acceptors', 'delta_pI', 'delta_mw'
]

EXTRA_GEOM_COLS = [
    'contact_density', 'min_dna_distance', 'delta_sasa', 'delta_asa_binding'
]

MECH_COLS = [
    'delta_hb_sidechain', 'is_hb_disrupted', 'hb_lost', 'hb_gained',
    'polar_contacts', 'nonpolar_contacts', 'delta_elec_energy',
    'delta_vdw_energy', 'delta_severe_clashes', 'delta_interface_contacts'
]


def run_build_mutation_signatures():
    print("=" * 80)
    print("STAGE 53 - STEP 03: BUILD COMPACT MUTATION SIGNATURES")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load training metadata and protein mask
    meta_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_tr['is_dna'].values
    assert np.sum(prot_mask) == TRAINING_N

    # 2. Load feature source files
    pda_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "pda_features_train.parquet")
    pda_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "pda_features_bench.parquet")
    mcsm_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "mcsm_features_train.parquet")
    mcsm_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "mcsm_features_bench.parquet")

    z48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    X_tr_A = z48["X_tr_A"].astype(np.float64)  # CN, ON, NP, SC (4 channels)
    X_bm_A = z48["X_bm_A"].astype(np.float64)

    # Filter to protein mutations for training
    pda_tr_prot = pda_tr[prot_mask].copy().reset_index(drop=True)
    mcsm_tr_prot = mcsm_tr[prot_mask].copy().reset_index(drop=True)

    assert len(pda_tr_prot) == TRAINING_N
    assert len(pda_bm) == BENCHMARK_N

    # 3. Build Chemistry Signatures
    X_chem_tr = np.nan_to_num(pda_tr_prot[CHEM_COLS].values.astype(np.float64), nan=0.0)
    X_chem_bm = np.nan_to_num(pda_bm[CHEM_COLS].values.astype(np.float64), nan=0.0)

    # 4. Build Geometry Signatures
    X_graph_tr = np.nan_to_num(mcsm_tr_prot[GRAPH_COLS].values.astype(np.float64), nan=0.0)
    X_graph_bm = np.nan_to_num(mcsm_bm[GRAPH_COLS].values.astype(np.float64), nan=0.0)
    
    X_extrageom_tr = np.nan_to_num(pda_tr_prot[EXTRA_GEOM_COLS].values.astype(np.float64), nan=0.0)
    X_extrageom_bm = np.nan_to_num(pda_bm[EXTRA_GEOM_COLS].values.astype(np.float64), nan=0.0)

    X_geom_tr = np.column_stack([X_graph_tr, X_extrageom_tr, X_tr_A])
    X_geom_bm = np.column_stack([X_graph_bm, X_extrageom_bm, X_bm_A])
    geom_names = list(GRAPH_COLS) + EXTRA_GEOM_COLS + ["contact_CN", "contact_ON", "contact_NP", "contact_SC"]

    # 5. Build Mechanism Signatures
    X_mech_tr = np.nan_to_num(pda_tr_prot[MECH_COLS].values.astype(np.float64), nan=0.0)
    X_mech_bm = np.nan_to_num(pda_bm[MECH_COLS].values.astype(np.float64), nan=0.0)

    # Save to NPZ
    out_file = STAGE53_RESULTS_DIR / "stage53_mutation_signatures.npz"
    np.savez_compressed(
        out_file,
        X_chem_tr=X_chem_tr,
        X_chem_bm=X_chem_bm,
        chem_names=np.array(CHEM_COLS),
        X_geom_tr=X_geom_tr,
        X_geom_bm=X_geom_bm,
        geom_names=np.array(geom_names),
        X_mech_tr=X_mech_tr,
        X_mech_bm=X_mech_bm,
        mech_names=np.array(MECH_COLS),
    )

    print(f"  [SAVED] {out_file}")
    print(f"  Chemistry Signatures: Shape {X_chem_tr.shape} ({len(CHEM_COLS)} features)")
    print(f"  Geometry Signatures:  Shape {X_geom_tr.shape} ({len(geom_names)} features)")
    print(f"  Mechanism Signatures: Shape {X_mech_tr.shape} ({len(MECH_COLS)} features)")
    print("=" * 80)


if __name__ == "__main__":
    run_build_mutation_signatures()
