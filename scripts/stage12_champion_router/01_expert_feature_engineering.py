"""
Stage 12 - Step 01: Six Expert Router Feature Engineering
==========================================================
Per Stage 12 Mission:
  Six mechanistic expert feature banks:
    1. Protein  — amino acid physicochemistry deltas
    2. DNA      — base transition/stacking/groove geometry
    3. Sequence — evolutionary conservation, BLOSUM62, entropy
    4. Interface — contact rewiring, salt bridges, H-bond changes
    5. Physics  — energy terms (elec, vdW, H-bond, solvation, packing, stacking)
    6. Analog   — KNN structural fingerprint (built in Step 05)

  Outputs:
    data/stage12/features/stage12_expert_features_train.parquet
    data/stage12/features/stage12_expert_features_bench.parquet
    results/stage12/expert_feature_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


# ── Amino acid property tables ─────────────────────────────────────────────────
AA_CHARGE = {
    'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0, 'Q': 0, 'E': -1,
    'G': 0, 'H': 0.1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0,
    'P': 0, 'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0
}
AA_VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}
AA_HYDRO = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}
AA_HBOND_DONORS = {
    'A': 1, 'R': 5, 'N': 3, 'D': 1, 'C': 1, 'Q': 3, 'E': 1,
    'G': 1, 'H': 3, 'I': 1, 'L': 1, 'K': 3, 'M': 1, 'F': 1,
    'P': 0, 'S': 2, 'T': 2, 'W': 2, 'Y': 2, 'V': 1
}
AA_HBOND_ACCEPTORS = {
    'A': 1, 'R': 1, 'N': 2, 'D': 4, 'C': 1, 'Q': 2, 'E': 4,
    'G': 1, 'H': 2, 'I': 1, 'L': 1, 'K': 1, 'M': 2, 'F': 1,
    'P': 1, 'S': 2, 'T': 2, 'W': 1, 'Y': 2, 'V': 1
}
AA_POLAR = {
    'A': 0, 'R': 1, 'N': 1, 'D': 1, 'C': 1, 'Q': 1, 'E': 1,
    'G': 0, 'H': 1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0,
    'P': 0, 'S': 1, 'T': 1, 'W': 0, 'Y': 1, 'V': 0
}
AA_AROMATIC = {aa: int(aa in {'F', 'Y', 'W', 'H'}) for aa in AA_CHARGE}
AA_PROLINE = {aa: int(aa == 'P') for aa in AA_CHARGE}
AA_GLYCINE = {aa: int(aa == 'G') for aa in AA_CHARGE}

# BLOSUM62 diagonal entries (self-similarity)
BLOSUM62_DIAG = {
    'A': 4, 'R': 5, 'N': 6, 'D': 6, 'C': 9, 'Q': 5, 'E': 5,
    'G': 6, 'H': 8, 'I': 4, 'L': 4, 'K': 5, 'M': 5, 'F': 6,
    'P': 7, 'S': 4, 'T': 5, 'W': 11, 'Y': 7, 'V': 4
}

# DNA base properties
DNA_PURINE = {'A': 1, 'G': 1, 'C': 0, 'T': 0, 'U': 0}
DNA_GC_CONTENT = {'A': 0, 'G': 1, 'C': 1, 'T': 0, 'U': 0}
DNA_MW = {'A': 313.2, 'G': 329.2, 'C': 289.2, 'T': 304.2, 'U': 306.2}
DNA_STACKING = {'A': 0.82, 'G': 0.78, 'C': 0.59, 'T': 0.63, 'U': 0.59}

AMINO_ACIDS = list(AA_CHARGE.keys())
DNA_BASES = ['A', 'G', 'C', 'T', 'U']


def safe_get(d, key, default=0.0):
    return d.get(str(key).upper(), default)


def build_protein_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expert 1: Protein physicochemistry delta features."""
    wt = df.get('wt_aa', pd.Series(['?'] * len(df))).fillna('?').str.upper()
    mut = df.get('mut_aa', pd.Series(['?'] * len(df))).fillna('?').str.upper()

    feat = pd.DataFrame(index=df.index)
    feat['prot_delta_charge'] = wt.map(AA_CHARGE).fillna(0) - mut.map(AA_CHARGE).fillna(0)
    feat['prot_delta_volume'] = wt.map(AA_VOLUME).fillna(0) - mut.map(AA_VOLUME).fillna(0)
    feat['prot_delta_hydro'] = wt.map(AA_HYDRO).fillna(0) - mut.map(AA_HYDRO).fillna(0)
    feat['prot_delta_hbond_donors'] = wt.map(AA_HBOND_DONORS).fillna(0) - mut.map(AA_HBOND_DONORS).fillna(0)
    feat['prot_delta_hbond_acceptors'] = wt.map(AA_HBOND_ACCEPTORS).fillna(0) - mut.map(AA_HBOND_ACCEPTORS).fillna(0)
    feat['prot_delta_polar'] = wt.map(AA_POLAR).fillna(0).astype(float) - mut.map(AA_POLAR).fillna(0).astype(float)
    feat['prot_delta_aromatic'] = wt.map(AA_AROMATIC).fillna(0).astype(float) - mut.map(AA_AROMATIC).fillna(0).astype(float)
    feat['prot_wt_is_proline'] = wt.map(AA_PROLINE).fillna(0).astype(float)
    feat['prot_mut_is_proline'] = mut.map(AA_PROLINE).fillna(0).astype(float)
    feat['prot_wt_is_glycine'] = wt.map(AA_GLYCINE).fillna(0).astype(float)
    feat['prot_mut_is_glycine'] = mut.map(AA_GLYCINE).fillna(0).astype(float)
    feat['prot_blosum_wt_self'] = wt.map(BLOSUM62_DIAG).fillna(4).astype(float)
    feat['prot_blosum_mut_self'] = mut.map(BLOSUM62_DIAG).fillna(4).astype(float)
    feat['prot_blosum_delta'] = feat['prot_blosum_wt_self'] - feat['prot_blosum_mut_self']
    feat['prot_charge_change_binary'] = (feat['prot_delta_charge'] != 0).astype(float)
    feat['prot_sign_charge_wt'] = np.sign(wt.map(AA_CHARGE).fillna(0))
    feat['prot_sign_charge_mut'] = np.sign(mut.map(AA_CHARGE).fillna(0))
    feat['prot_charge_reversal'] = ((feat['prot_sign_charge_wt'] != 0) & 
                                    (feat['prot_sign_charge_mut'] != 0) &
                                    (feat['prot_sign_charge_wt'] != feat['prot_sign_charge_mut'])).astype(float)
    feat['prot_size_increase'] = (feat['prot_delta_volume'] < -20).astype(float)
    feat['prot_size_decrease'] = (feat['prot_delta_volume'] > 20).astype(float)

    # Structural context features (if available in df)
    for col in ['sasa_wt', 'sasa_mut', 'bfactor_wt', 'packing_density_wt',
                'hbond_count_wt', 'hbond_count_mut', 'contact_count_wt']:
        if col in df.columns:
            feat[f'prot_{col}'] = df[col].fillna(0.0)

    return feat


def build_dna_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expert 2: DNA base property deltas."""
    wt_base = df.get('wt_base', pd.Series(['?'] * len(df))).fillna('?').str.upper()
    mut_base = df.get('mut_base', pd.Series(['?'] * len(df))).fillna('?').str.upper()
    is_dna = df.get('molecule_type', pd.Series(['protein'] * len(df))).fillna('protein').str.lower().str.contains('dna|rna')

    feat = pd.DataFrame(index=df.index)
    feat['dna_is_dna_mutation'] = is_dna.astype(float)
    feat['dna_wt_is_purine'] = wt_base.map(DNA_PURINE).fillna(0.0)
    feat['dna_mut_is_purine'] = mut_base.map(DNA_PURINE).fillna(0.0)
    feat['dna_transition'] = ((feat['dna_wt_is_purine'] == feat['dna_mut_is_purine']) & is_dna).astype(float)
    feat['dna_transversion'] = ((feat['dna_wt_is_purine'] != feat['dna_mut_is_purine']) & is_dna).astype(float)
    feat['dna_wt_gc'] = wt_base.map(DNA_GC_CONTENT).fillna(0.0)
    feat['dna_mut_gc'] = mut_base.map(DNA_GC_CONTENT).fillna(0.0)
    feat['dna_delta_gc'] = feat['dna_wt_gc'] - feat['dna_mut_gc']
    feat['dna_delta_mw'] = wt_base.map(DNA_MW).fillna(0.0) - mut_base.map(DNA_MW).fillna(0.0)
    feat['dna_delta_stacking'] = wt_base.map(DNA_STACKING).fillna(0.0) - mut_base.map(DNA_STACKING).fillna(0.0)
    feat['dna_gc_to_at'] = ((feat['dna_wt_gc'] == 1) & (feat['dna_mut_gc'] == 0)).astype(float)
    feat['dna_at_to_gc'] = ((feat['dna_wt_gc'] == 0) & (feat['dna_mut_gc'] == 1)).astype(float)

    # DNA position context (if available)
    for col in ['position_in_strand', 'groove_type', 'base_pair_hydrogen_bonds_wt',
                'base_pair_hydrogen_bonds_mut', 'dna_protein_contacts_wt']:
        if col in df.columns:
            feat[f'dna_{col}'] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    return feat


def build_sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expert 3: Evolutionary conservation, BLOSUM substitution, sequence context."""
    wt = df.get('wt_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()
    mut = df.get('mut_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()

    feat = pd.DataFrame(index=df.index)

    # Residue position
    feat['seq_residue_position'] = pd.to_numeric(df.get('position', pd.Series([0] * len(df))), errors='coerce').fillna(0.0)
    feat['seq_log1p_position'] = np.log1p(feat['seq_residue_position'].abs())

    # Conservation proxy (BLOSUM self-score of WT as proxy for evolutionary conservation)
    feat['seq_wt_blosum_self'] = wt.map(BLOSUM62_DIAG).fillna(4).astype(float)
    feat['seq_mut_blosum_self'] = mut.map(BLOSUM62_DIAG).fillna(4).astype(float)

    # Amino acid frequency (rough Shannon entropy proxy)
    AA_FREQ = {
        'A': 0.074, 'R': 0.042, 'N': 0.044, 'D': 0.059, 'C': 0.033,
        'Q': 0.037, 'E': 0.058, 'G': 0.074, 'H': 0.029, 'I': 0.038,
        'L': 0.076, 'K': 0.072, 'M': 0.018, 'F': 0.040, 'P': 0.050,
        'S': 0.081, 'T': 0.062, 'W': 0.013, 'Y': 0.033, 'V': 0.068
    }
    freq_wt = wt.map(AA_FREQ).fillna(0.05)
    freq_mut = mut.map(AA_FREQ).fillna(0.05)
    feat['seq_wt_freq'] = freq_wt
    feat['seq_mut_freq'] = freq_mut
    feat['seq_delta_freq'] = freq_wt - freq_mut
    feat['seq_substitution_rarity'] = -np.log(freq_mut + 1e-9)
    feat['seq_wt_entropy_proxy'] = -freq_wt * np.log(freq_wt + 1e-9)

    # Chain type
    if 'chain_type' in df.columns:
        feat['seq_chain_is_protein'] = (df['chain_type'].fillna('protein').str.lower() == 'protein').astype(float)
    else:
        feat['seq_chain_is_protein'] = 1.0

    # Sources encoded
    if 'sources_combined' in df.columns:
        feat['seq_n_sources'] = df['sources_combined'].fillna('').str.count(';') + 1
    else:
        feat['seq_n_sources'] = 1

    return feat


def build_interface_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expert 4: Protein-DNA interface contact rewiring features."""
    feat = pd.DataFrame(index=df.index)

    # Interface contact columns (use available columns, fallback to 0)
    contact_cols = [
        'interface_contacts_wt', 'interface_contacts_mut',
        'salt_bridge_wt', 'salt_bridge_mut',
        'hbond_interface_wt', 'hbond_interface_mut',
        'water_mediated_wt', 'water_mediated_mut',
        'vdw_contacts_wt', 'vdw_contacts_mut',
        'hydrophobic_contacts_wt', 'hydrophobic_contacts_mut',
    ]
    for col in contact_cols:
        src = col.replace('_wt', '').replace('_mut', '')
        if col in df.columns:
            feat[f'int_{col}'] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Delta interface contacts
    if 'interface_contacts_wt' in df.columns and 'interface_contacts_mut' in df.columns:
        feat['int_delta_contacts'] = (
            pd.to_numeric(df['interface_contacts_wt'], errors='coerce').fillna(0) -
            pd.to_numeric(df['interface_contacts_mut'], errors='coerce').fillna(0)
        )
    else:
        feat['int_delta_contacts'] = 0.0

    if 'hbond_interface_wt' in df.columns and 'hbond_interface_mut' in df.columns:
        feat['int_delta_hbond'] = (
            pd.to_numeric(df['hbond_interface_wt'], errors='coerce').fillna(0) -
            pd.to_numeric(df['hbond_interface_mut'], errors='coerce').fillna(0)
        )
    else:
        feat['int_delta_hbond'] = 0.0

    # PDB group feature (structural family)
    if 'pdb_id' in df.columns:
        pdb_ids = df['pdb_id'].fillna('UNK')
        pdb_groups = pdb_ids.factorize()[0].astype(float)
        feat['int_pdb_group_id'] = pdb_groups
    else:
        feat['int_pdb_group_id'] = 0.0

    # Interface position features
    for col in ['dist_to_interface', 'buried_surface_area_change', 'is_interface_residue']:
        if col in df.columns:
            feat[f'int_{col}'] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Molecular type at interface
    if 'molecule_type' in df.columns:
        feat['int_is_dna_interface'] = df['molecule_type'].fillna('').str.lower().str.contains('dna|rna').astype(float)
    else:
        feat['int_is_dna_interface'] = 0.0

    return feat


def build_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expert 5: Mechanistic energy term features."""
    feat = pd.DataFrame(index=df.index)

    # Energy terms (from existing physics features if available)
    energy_cols = [
        'delta_elec', 'delta_vdw', 'delta_hbond', 'delta_solv',
        'delta_pack', 'delta_stack', 'total_energy_change',
        'coulomb_wt', 'coulomb_mut', 'lj_wt', 'lj_mut',
        'solvation_wt', 'solvation_mut',
    ]
    # Try to load from stage4 physics directory
    physics_cols_found = []
    for col in energy_cols:
        if col in df.columns:
            feat[f'phys_{col}'] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
            physics_cols_found.append(col)

    # Fallback physics from amino acid properties
    wt = df.get('wt_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()
    mut = df.get('mut_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()

    # Electrostatic proxy from charge
    wt_chg = wt.map(AA_CHARGE).fillna(0.0)
    mut_chg = mut.map(AA_CHARGE).fillna(0.0)
    feat['phys_proxy_delta_elec'] = wt_chg - mut_chg
    feat['phys_proxy_elec_magnitude'] = (wt_chg - mut_chg).abs()
    feat['phys_proxy_charge_burial'] = wt_chg * mut_chg  # like-charge repulsion indicator

    # van der Waals proxy from volume
    wt_vol = wt.map(AA_VOLUME).fillna(100.0)
    mut_vol = mut.map(AA_VOLUME).fillna(100.0)
    feat['phys_proxy_delta_vdw'] = wt_vol - mut_vol
    feat['phys_proxy_vdw_strain'] = np.abs(wt_vol - mut_vol) / (wt_vol + 1.0)

    # H-bond proxy
    wt_hb = wt.map(AA_HBOND_DONORS).fillna(0) + wt.map(AA_HBOND_ACCEPTORS).fillna(0)
    mut_hb = mut.map(AA_HBOND_DONORS).fillna(0) + mut.map(AA_HBOND_ACCEPTORS).fillna(0)
    feat['phys_proxy_delta_hbond'] = wt_hb.astype(float) - mut_hb.astype(float)

    # Solvation proxy from hydrophobicity
    feat['phys_proxy_delta_solv'] = wt.map(AA_HYDRO).fillna(0.0) - mut.map(AA_HYDRO).fillna(0.0)
    feat['phys_proxy_burial_change'] = (
        wt.map(AA_POLAR).fillna(0).astype(float) - mut.map(AA_POLAR).fillna(0).astype(float)
    )

    return feat


def build_structural_fingerprint(df: pd.DataFrame) -> np.ndarray:
    """Build a compact structural fingerprint for analog retrieval (Step 05)."""
    wt = df.get('wt_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()
    mut = df.get('mut_aa', pd.Series(['A'] * len(df))).fillna('A').str.upper()

    fp = np.column_stack([
        wt.map(AA_CHARGE).fillna(0).values,
        mut.map(AA_CHARGE).fillna(0).values,
        wt.map(AA_VOLUME).fillna(100).values / 200.0,
        mut.map(AA_VOLUME).fillna(100).values / 200.0,
        wt.map(AA_HYDRO).fillna(0).values / 5.0,
        mut.map(AA_HYDRO).fillna(0).values / 5.0,
        pd.to_numeric(df.get('position', pd.Series([0] * len(df))), errors='coerce').fillna(0).values / 500.0,
    ])
    return fp.astype(np.float32)


def standardize_features(df_tr: pd.DataFrame, df_bm: pd.DataFrame, prefix: str):
    """Standard-scale both datasets using training statistics only."""
    scaler = StandardScaler()
    arr_tr = scaler.fit_transform(df_tr.values.astype(np.float64))
    arr_bm = scaler.transform(df_bm.values.astype(np.float64))
    cols = df_tr.columns.tolist()
    return (
        pd.DataFrame(arr_tr, columns=cols, index=df_tr.index),
        pd.DataFrame(arr_bm, columns=cols, index=df_bm.index),
        scaler
    )


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 01: SIX EXPERT ROUTER FEATURE ENGINEERING")
    print("=" * 80)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    out_dir = "data/stage12/features"
    model_dir = "models/stage12"

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    print(f"Loaded training set:   N={len(df_tr)}")
    print(f"Loaded benchmark set:  N={len(df_bm)}")
    assert len(df_tr) == 850, f"Expected 850 training, got {len(df_tr)}"
    assert len(df_bm) == 976, f"Expected 976 benchmark, got {len(df_bm)}"

    # ── Column aliasing: normalize column names across dataset versions ────────
    # The actual manifests use: wt_entity/mut_entity (AA codes), pos (residue index)
    # Feature builders expect:  wt_aa, mut_aa, position
    def add_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'wt_aa' not in df.columns and 'wt_entity' in df.columns:
            df['wt_aa'] = df['wt_entity'].fillna('A').str.strip().str.upper().str[:1]
        if 'mut_aa' not in df.columns and 'mut_entity' in df.columns:
            df['mut_aa'] = df['mut_entity'].fillna('A').str.strip().str.upper().str[:1]
        if 'position' not in df.columns and 'pos' in df.columns:
            df['position'] = df['pos']
        if 'wt_base' not in df.columns and 'wt_entity' in df.columns:
            # For DNA mutations, wt_entity may contain base code
            is_dna = df.get('mutation_class', pd.Series(['protein'] * len(df))).fillna('protein').str.lower().str.contains('dna')
            df['wt_base'] = df['wt_entity'].where(is_dna, '').fillna('').str.strip().str.upper().str[:1]
        if 'mut_base' not in df.columns and 'mut_entity' in df.columns:
            is_dna = df.get('mutation_class', pd.Series(['protein'] * len(df))).fillna('protein').str.lower().str.contains('dna')
            df['mut_base'] = df['mut_entity'].where(is_dna, '').fillna('').str.strip().str.upper().str[:1]
        return df

    df_tr = add_column_aliases(df_tr)
    df_bm = add_column_aliases(df_bm)

    # Also try to load stage4 physics features if they exist
    phys_tr_path = "data/unified_2026/stage4/physics"
    if os.path.isdir(phys_tr_path):
        phys_files = [f for f in os.listdir(phys_tr_path) if f.endswith('.parquet')]
        if phys_files:
            df_phys = pd.read_parquet(os.path.join(phys_tr_path, phys_files[0]))
            print(f"Found physics features: {list(df_phys.columns[:10])}")

    expert_builders = [
        ('protein', build_protein_features),
        ('dna', build_dna_features),
        ('sequence', build_sequence_features),
        ('interface', build_interface_features),
        ('physics', build_physics_features),
    ]

    all_tr_feats = {}
    all_bm_feats = {}
    summary = {}

    import joblib
    os.makedirs(os.path.join(model_dir, 'scalers'), exist_ok=True)

    for name, builder in expert_builders:
        print(f"\nBuilding {name} expert features...")
        feat_tr = builder(df_tr)
        feat_bm = builder(df_bm)

        # Replace any remaining NaN/Inf
        feat_tr = feat_tr.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        feat_bm = feat_bm.replace([np.inf, -np.inf], 0.0).fillna(0.0)

        # Align columns
        common_cols = list(feat_tr.columns)
        feat_bm = feat_bm.reindex(columns=common_cols, fill_value=0.0)

        feat_tr_scaled, feat_bm_scaled, scaler = standardize_features(feat_tr, feat_bm, name)

        scaler_path = os.path.join(model_dir, 'scalers', f'scaler_{name}.pkl')
        joblib.dump(scaler, scaler_path)

        all_tr_feats[name] = feat_tr_scaled
        all_bm_feats[name] = feat_bm_scaled
        summary[name] = {
            'n_features': len(common_cols),
            'columns': common_cols,
            'scaler_path': scaler_path
        }
        print(f"  → {len(common_cols)} features | train NaN={feat_tr_scaled.isna().sum().sum()} | bench NaN={feat_bm_scaled.isna().sum().sum()}")

    # Build structural fingerprint for analog retrieval
    print("\nBuilding structural fingerprint for analog retrieval...")
    fp_tr = build_structural_fingerprint(df_tr)
    fp_bm = build_structural_fingerprint(df_bm)
    np.save(os.path.join(out_dir, 'structural_fingerprint_train.npy'), fp_tr)
    np.save(os.path.join(out_dir, 'structural_fingerprint_bench.npy'), fp_bm)
    summary['structural_fingerprint'] = {'n_features': fp_tr.shape[1], 'shape_train': list(fp_tr.shape)}

    # Combine all expert features into single parquet with expert prefix
    df_all_tr = pd.concat(list(all_tr_feats.values()), axis=1)
    df_all_bm = pd.concat(list(all_bm_feats.values()), axis=1)

    # Add identifiers
    df_all_tr.insert(0, 'mutation_id', df_tr['mutation_id'].values)
    df_all_bm.insert(0, 'mutation_id', df_bm['mutation_id'].values)
    df_all_tr.insert(1, 'y_true', df_tr['ddg'].values)
    df_all_bm.insert(1, 'y_true', df_bm['ddg'].values)

    # Per-expert parquets
    for name in all_tr_feats:
        cols_name = all_tr_feats[name].columns.tolist()
        df_e_tr = all_tr_feats[name].copy()
        df_e_tr.insert(0, 'mutation_id', df_tr['mutation_id'].values)
        df_e_tr.insert(1, 'y_true', df_tr['ddg'].values)
        df_e_bm = all_bm_feats[name].copy()
        df_e_bm.insert(0, 'mutation_id', df_bm['mutation_id'].values)
        df_e_bm.insert(1, 'y_true', df_bm['ddg'].values)
        df_e_tr.to_parquet(os.path.join(out_dir, f'expert_{name}_train.parquet'), index=False)
        df_e_bm.to_parquet(os.path.join(out_dir, f'expert_{name}_bench.parquet'), index=False)

    # Full combined parquets
    df_all_tr.to_parquet(os.path.join(out_dir, 'stage12_expert_features_train.parquet'), index=False)
    df_all_bm.to_parquet(os.path.join(out_dir, 'stage12_expert_features_bench.parquet'), index=False)

    # Save summary
    summary['total_features'] = int(df_all_tr.shape[1] - 2)
    summary_path = "results/stage12/expert_feature_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved combined feature files:")
    print(f"  Train: {df_all_tr.shape} → {out_dir}/stage12_expert_features_train.parquet")
    print(f"  Bench: {df_all_bm.shape} → {out_dir}/stage12_expert_features_bench.parquet")
    print(f"  Summary: {summary_path}")
    print(f"\n  Total expert features: {summary['total_features']}")
    print("  NaN check train:", df_all_tr.iloc[:, 2:].isna().sum().sum())
    print("  NaN check bench:", df_all_bm.iloc[:, 2:].isna().sum().sum())
    print("\n✓ Step 01 complete — six expert feature banks built.")
    print("=" * 80)


if __name__ == '__main__':
    main()
