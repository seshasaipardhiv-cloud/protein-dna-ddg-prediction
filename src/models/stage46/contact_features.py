"""
Stage 46 - Official PDA Contact-Field Feature Extraction
Constructs the 6 representation modes defined in Section 7:
  - Model 1: Raw official four PDA contact features (CN_mut_1, NP_wild_1_diff, ON, SC_wild_diff)
  - Model 2: WT/MUT contact differences
  - Model 3: WT features + MUT features (constituent element contact breakdown)
  - Model 4: Normalized contact ratios (scale-invariant dimensionless features)
  - Model 5: Raw + delta contact representation
  - Model 6: Contact representation + Stage 41 uncertainty
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

OFFICIAL_4_CONTACT_NAMES = [
    "CN_mut_1",
    "NP_wild_1_diff",
    "ON",
    "SC_wild_diff"
]

def extract_contact_representations(
    df_features: pd.DataFrame,
    y_stage41: np.ndarray = None,
) -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """
    Extracts all 6 contact feature matrices from the feature dataframe.
    Returns dictionary mapping representation name to (X_matrix, feature_names).
    """
    tot = np.maximum(df_features["total_contacts"].values.astype(np.float64), 1.0)
    cn = df_features["contacts_CN"].values.astype(np.float64)
    oo = df_features["contacts_OO"].values.astype(np.float64)
    np_c = df_features["contacts_NP"].values.astype(np.float64)
    no = df_features["contacts_NO"].values.astype(np.float64)
    delta_iface = df_features["delta_interface_contacts"].values.astype(np.float64)

    # 1. Model 1: Raw Official Four PDA Contact Features
    f_cn = cn / tot
    f_np = (oo - np_c) / tot
    f_on = no
    f_sc = delta_iface
    X1 = np.column_stack([f_cn, f_np, f_on, f_sc])
    names1 = OFFICIAL_4_CONTACT_NAMES

    # 2. Model 2: WT/MUT Contact Differences
    diff_cols = ["delta_interface_contacts", "delta_donors", "delta_acceptors", "delta_hb_sidechain"]
    X2 = df_features[diff_cols].values.astype(np.float64)
    names2 = diff_cols

    # 3. Model 3: WT + MUT Constituent Features
    wt_elem_cols = [
        "contacts_CC", "contacts_CN", "contacts_CO", "contacts_NN",
        "contacts_NO", "contacts_OO", "contacts_CP", "contacts_NP", "contacts_OP"
    ]
    elem_vals = df_features[wt_elem_cols].values.astype(np.float64)
    tot_vals = df_features["total_contacts"].values.astype(np.float64)[:, None]
    mut_tot_vals = (tot_vals + delta_iface[:, None])
    X3 = np.hstack([elem_vals, tot_vals, mut_tot_vals])
    names3 = wt_elem_cols + ["total_contacts_wt", "total_contacts_mut"]

    # 4. Model 4: Normalized Contact Ratios (Dimensionless & Scale-Invariant)
    X4 = np.column_stack([
        cn / tot,
        np_c / tot,
        no / tot,
        oo / tot,
        df_features["polar_contacts"].values.astype(np.float64) / tot,
        df_features["nonpolar_contacts"].values.astype(np.float64) / tot,
    ])
    names4 = [
        "ratio_CN", "ratio_NP", "ratio_NO", "ratio_OO", "ratio_polar", "ratio_nonpolar"
    ]

    # 5. Model 5: Raw + Delta Representation
    X5 = np.hstack([X1, X2])
    names5 = names1 + names2

    # 6. Model 6: Contact Representation + Stage 41 Uncertainty
    if y_stage41 is not None:
        s41_mag = np.abs(np.asarray(y_stage41, dtype=np.float64))[:, None]
        s41_sq = (s41_mag ** 2)
        X6 = np.hstack([X4, s41_mag, s41_sq])
        names6 = names4 + ["s41_magnitude", "s41_mag_squared"]
    else:
        # Default placeholder uncertainty
        u = np.zeros((len(df_features), 1), dtype=np.float64)
        X6 = np.hstack([X4, u])
        names6 = names4 + ["s41_uncertainty_placeholder"]

    return {
        "Model_1_Raw4": (X1, names1),
        "Model_2_Deltas": (X2, names2),
        "Model_3_WT_MUT": (X3, names3),
        "Model_4_NormRatios": (X4, names4),
        "Model_5_Raw_Deltas": (X5, names5),
        "Model_6_Contact_Uncertainty": (X6, names6),
    }
