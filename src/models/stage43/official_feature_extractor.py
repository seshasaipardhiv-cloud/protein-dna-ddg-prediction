"""
Stage 43: Official PDA-MutPred Feature Extractor
==================================================
Maps the 10 official DS-branch features from pdpredict_new_github.py
to available data sources in this project.

Official DS feature vector (from line 1098 of pdpredict_new_github.py):
    combo = ['37.2', '41', 'CN_mut_1', 'NP_wild_1_diff', 'ON',
             'SC_wild_diff', 'StabilityGroup2_mut', 'aa:aa_x',
             'diff_donor', 'helix dipole']

For each feature, documents:
  - Exact derivation from official code
  - Best available source in this project
  - Availability rating: EXACT | APPROXIMATE | FALLBACK | UNAVAILABLE

CRITICAL EXTERNAL TOOL FAILURES (Windows environment):
  - FoldX: NOT AVAILABLE → StabilityGroup2_mut, helix dipole UNAVAILABLE
  - HBplus: NOT AVAILABLE (Linux binary) → diff_donor from BioPython N-H/O-H
  - x3dna-dssr: NOT AVAILABLE (Linux binary) → aa:aa UNAVAILABLE

This module DOES NOT silently substitute unavailable features.
Each feature is labeled with its source quality.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List

from src.models.stage43.gromiha_properties import get_prop37_diff, get_prop41_mut


# ─── Feature availability labels ────────────────────────────────────────────
EXACT      = 'EXACT'       # computed from same source as official
APPROXIMATE = 'APPROXIMATE' # similar but not identical computation
FALLBACK   = 'FALLBACK'    # best available substitute with documented difference
UNAVAILABLE = 'UNAVAILABLE' # requires tool not available on this platform

FEATURE_AVAILABILITY = {
    '37.2':              FALLBACK,    # Gromiha prop37 not in repo; KD scale used
    '41':                FALLBACK,    # Gromiha prop41 not in repo; CF scale used
    'CN_mut_1':          APPROXIMATE, # NC/total contacts from Stage42 (WT, not MUT-specific)
    'NP_wild_1_diff':    APPROXIMATE, # OO/total - NP/total from Stage42
    'ON':                APPROXIMATE, # ON raw counts from Stage42 (WT)
    'SC_wild_diff':      FALLBACK,    # No sulfur tracking; use zero (SO-SC=0 when no Cys)
    'StabilityGroup2_mut': UNAVAILABLE, # FoldX required
    'aa:aa_x':           APPROXIMATE, # x3dna unavailable; use sidechain H-bond count
    'diff_donor':        APPROXIMATE, # HBplus unavailable; use BioPython delta_donors
    'helix dipole':      UNAVAILABLE, # FoldX required
}

# Features that have exact or approximate values (not UNAVAILABLE)
COMPUTABLE_FEATURES = [
    f for f, avail in FEATURE_AVAILABILITY.items()
    if avail != UNAVAILABLE
]

# ─── Feature extraction function ─────────────────────────────────────────────

def extract_official_ds_features(
    wt_aa: str,
    mut_aa: str,
    # From Stage42 interface physics (per mutation):
    total_contacts_wt: float = 0.0,
    contacts_CN_wt: float = 0.0,     # C(prot)-N(DNA) in WT
    contacts_OO_wt: float = 0.0,     # O(prot)-O(DNA) in WT
    contacts_NP_wt: float = 0.0,     # N(prot)-P(DNA) in WT
    contacts_ON_wt: float = 0.0,     # O(prot)-N(DNA) in WT
    contacts_SC_wt: float = 0.0,     # S(prot)-C(DNA) in WT (zero if no Cys in interface)
    total_contacts_mut: float = 0.0,
    contacts_NC_mut: float = 0.0,    # N(prot)-C(DNA) in MUT (NC is CN reversed)
    contacts_OO_mut: float = 0.0,    # O(prot)-O(DNA) in MUT
    contacts_SO_mut: float = 0.0,    # S(prot)-O(DNA) in MUT
    # From Stage42 H-bond features:
    sc_donors_wt: float = 0.0,
    sc_donors_mut: float = 0.0,
    hb_sidechain_wt: float = 0.0,    # proxy for aa:aa_x
    # FoldX outputs (UNAVAILABLE):
    stability_group2_mut: Optional[float] = None,
    helix_dipole_wt: Optional[float] = None,
) -> Dict[str, float]:
    """
    Extract the 10 official DS features for one mutation.
    
    Returns dict with feature name → value.
    UNAVAILABLE features are set to NaN and must be handled by caller.
    """

    # ── 1. '37.2' — Gromiha prop37 difference ─────────────────────────────
    f_37_2 = get_prop37_diff(wt_aa, mut_aa)

    # ── 2. '41' — Gromiha prop41 of mutant ────────────────────────────────
    f_41 = get_prop41_mut(mut_aa)

    # ── 3. 'CN_mut_1' — NC contacts of mutant / total mutant contacts ─────
    # Official: cnm = sum(cnm_count)/sum(totm)
    # where cnm_count accumulates 'NC' atom pairs from mutant structure
    # Approximation: we use contacts_NC_mut / total_contacts_mut from Stage42
    # NOTE: Stage42 computed WT contacts only; this is labeled APPROXIMATE
    if total_contacts_mut > 0:
        f_CN_mut_1 = contacts_NC_mut / total_contacts_mut
    elif total_contacts_wt > 0:
        # Fallback: use WT contacts as proxy (same order of magnitude)
        f_CN_mut_1 = contacts_CN_wt / total_contacts_wt
    else:
        f_CN_mut_1 = 0.0

    # ── 4. 'NP_wild_1_diff' — OO_mut/tot_mut - NP_wt/tot_wt ──────────────
    # Official: npm=sum(npm_count)/sum(totm), npw=sum(np_count)/sum(tot)
    #           np_diff = npm - npw
    # where npm_count = OO contacts of mutant, np_count = NP contacts of WT
    npm_frac = contacts_OO_mut / total_contacts_mut if total_contacts_mut > 0 else 0.0
    npw_frac = contacts_NP_wt / total_contacts_wt if total_contacts_wt > 0 else 0.0
    f_NP_wild_1_diff = npm_frac - npw_frac

    # ── 5. 'ON' — O(prot)-N(DNA) raw contact count (WT) ──────────────────
    # Official: on = sum(on_count), where on_count = ON pairs from WT
    # Approximation: contacts_ON_wt from Stage42
    f_ON = float(contacts_ON_wt)

    # ── 6. 'SC_wild_diff' — SO_mut - SC_wt (raw) ──────────────────────────
    # Official: scw=sum(sc_count) (SC WT), scm=sum(scm_count) (SO MUT)
    #           sc_diff = scm - scw
    # These are sulfur contacts. Most proteins have few Cys/Met at interface.
    # Without per-mutation sulfur tracking, use Stage42 zero-valued fallback.
    f_SC_wild_diff = float(contacts_SO_mut - contacts_SC_wt)

    # ── 7. 'StabilityGroup2_mut' — FoldX StabilityGroup2 of mutant ────────
    if stability_group2_mut is not None:
        f_stab = float(stability_group2_mut)
    else:
        f_stab = np.nan  # UNAVAILABLE

    # ── 8. 'aa:aa_x' — x3dna H-bond aa:aa count (WT) ─────────────────────
    # Official: aa = len(df.loc[df["residue_pair"]=="aa:aa"])
    # from x3dna-dssr --get-hbond JSON output
    # Approximation: hb_sidechain_wt from Stage42 (BioPython H-bonds)
    f_aa_aa_x = float(hb_sidechain_wt)

    # ── 9. 'diff_donor' — HBplus donor(mut) - donor(wt) ──────────────────
    # Official: donor = count of HBplus lines matching the mutated residue in WT
    #          donorm = count of HBplus lines matching the residue in MUT structure
    #          diff_donor = donorm - donor
    # Approximation: sc_donors_mut - sc_donors_wt from Stage42
    f_diff_donor = float(sc_donors_mut - sc_donors_wt)

    # ── 10. 'helix dipole' — FoldX helix dipole (WT) ─────────────────────
    if helix_dipole_wt is not None:
        f_helix_dipole = float(helix_dipole_wt)
    else:
        f_helix_dipole = np.nan  # UNAVAILABLE

    return {
        '37.2':              f_37_2,
        '41':                f_41,
        'CN_mut_1':          f_CN_mut_1,
        'NP_wild_1_diff':    f_NP_wild_1_diff,
        'ON':                f_ON,
        'SC_wild_diff':      f_SC_wild_diff,
        'StabilityGroup2_mut': f_stab,
        'aa:aa_x':           f_aa_aa_x,
        'diff_donor':        f_diff_donor,
        'helix dipole':      f_helix_dipole,
    }


def build_feature_matrix(
    df_mutations: pd.DataFrame,
    df_physics: pd.DataFrame,
    df_hbonds: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the 10-feature DS matrix for all mutations in df_mutations.
    
    Args:
        df_mutations: rows with columns: canon_key, wt_entity, mut_entity
        df_physics:   Stage42 interface physics (canon_key index or column)
        df_hbonds:    Stage42 H-bond features (optional, canon_key index)
    
    Returns:
        (feature_df, availability_df) where:
          - feature_df has shape (N, 10) with official feature names
          - availability_df documents quality per feature per row
    """
    records = []
    avail_records = []

    # Build lookup dictionaries
    if 'canon_key' in df_physics.columns:
        phys = df_physics.set_index('canon_key')
    else:
        phys = df_physics

    if df_hbonds is not None:
        if 'canon_key' in df_hbonds.columns:
            hb = df_hbonds.set_index('canon_key')
        else:
            hb = df_hbonds
    else:
        hb = None

    for _, row in df_mutations.iterrows():
        key = row['canon_key']
        wt_aa = str(row['wt_entity']).upper().strip()
        mut_aa = str(row['mut_entity']).upper().strip()

        # Get physics features for this mutation
        p = phys.loc[key] if key in phys.index else pd.Series(dtype=float)

        # Contact counts from physics
        tot_wt  = float(p.get('N_contacts_total', 0) or 0)
        cn_wt   = float(p.get('N_contacts_CN', 0) or 0)
        oo_wt   = float(p.get('N_contacts_OO', 0) or 0)
        np_wt   = float(p.get('N_contacts_NP', 0) or 0)
        on_wt   = float(p.get('N_contacts_NO', 0) or 0)  # Note: NO vs ON naming

        # H-bond features
        if hb is not None and key in hb.index:
            hb_row = hb.loc[key]
            sc_don_wt  = float(hb_row.get('sc_donors_wt', 0) or 0)
            sc_don_mut = float(hb_row.get('sc_donors_mut', 0) or 0)
            hb_sc_wt   = float(hb_row.get('hb_sidechain_wt', 0) or 0)
        else:
            sc_don_wt = sc_don_mut = hb_sc_wt = 0.0

        feats = extract_official_ds_features(
            wt_aa=wt_aa,
            mut_aa=mut_aa,
            total_contacts_wt=tot_wt,
            contacts_CN_wt=cn_wt,
            contacts_OO_wt=oo_wt,
            contacts_NP_wt=np_wt,
            contacts_ON_wt=on_wt,
            contacts_SC_wt=0.0,   # sulfur tracking unavailable
            total_contacts_mut=tot_wt,  # MUT structure not separately computed
            contacts_NC_mut=cn_wt,      # approximation: use WT
            contacts_OO_mut=oo_wt,      # approximation: use WT
            contacts_SO_mut=0.0,
            sc_donors_wt=sc_don_wt,
            sc_donors_mut=sc_don_mut,
            hb_sidechain_wt=hb_sc_wt,
            stability_group2_mut=None,   # FoldX unavailable
            helix_dipole_wt=None,        # FoldX unavailable
        )

        feats['canon_key'] = key
        records.append(feats)

        avail = {
            'canon_key':         key,
            '37.2_avail':        FEATURE_AVAILABILITY['37.2'],
            '41_avail':          FEATURE_AVAILABILITY['41'],
            'CN_mut_1_avail':    FEATURE_AVAILABILITY['CN_mut_1'],
            'NP_wild_1_diff_avail': FEATURE_AVAILABILITY['NP_wild_1_diff'],
            'ON_avail':          FEATURE_AVAILABILITY['ON'],
            'SC_wild_diff_avail': FEATURE_AVAILABILITY['SC_wild_diff'],
            'StabilityGroup2_mut_avail': FEATURE_AVAILABILITY['StabilityGroup2_mut'],
            'aa:aa_x_avail':     FEATURE_AVAILABILITY['aa:aa_x'],
            'diff_donor_avail':  FEATURE_AVAILABILITY['diff_donor'],
            'helix dipole_avail': FEATURE_AVAILABILITY['helix dipole'],
        }
        avail_records.append(avail)

    feature_df = pd.DataFrame(records).set_index('canon_key')
    avail_df = pd.DataFrame(avail_records).set_index('canon_key')
    return feature_df, avail_df


if __name__ == '__main__':
    print("Official PDA-MutPred Feature Extractor")
    print()
    print("Feature availability:")
    for feat, avail in FEATURE_AVAILABILITY.items():
        print(f"  {feat:<25s}: {avail}")
    print()
    computable = sum(1 for v in FEATURE_AVAILABILITY.values() if v != UNAVAILABLE)
    print(f"Computable: {computable}/10 features")
    unavailable = sum(1 for v in FEATURE_AVAILABILITY.values() if v == UNAVAILABLE)
    print(f"UNAVAILABLE (FoldX required): {unavailable}/10 features")
