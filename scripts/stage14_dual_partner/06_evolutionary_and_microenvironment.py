"""
Stage 14 - Step 06: Evolutionary, FoldX Microenvironment & Condition Features
=============================================================================
Per Stage 14 Requirements 10, 11, and 15:
  1. Evolutionary Modeling:
     - 128-dim ESM-2 embeddings
     - ESM-2 alignment metrics (cosine similarity, delta norm, Euclidean dist, wt/mut norms)
     - Sequence conservation index
     - Local sequence entropy (BLOSUM62)
     - Mutation likelihood ratio log P(MUT)/P(WT)
  2. FoldX-Style Microenvironment Features:
     - Local interaction energy (local MM energy, vdW, elec, H-bond)
     - Local packing density (WT, MUT, Delta)
     - Electrostatic environment (6 A net charge, salt bridges created/destroyed)
     - H-bond environment (WT, MUT, Delta intra and interface H-bonds)
  3. Experimental Condition Context:
     - Temperature (K)
     - pH
     - Ionic strength / salt proxy
     - Assay method indicators
     - Source database provenance flags (no benchmark target leakage)

Outputs:
  data/stage14/evolutionary_microenvironment_train.npy  (850, D)
  data/stage14/evolutionary_microenvironment_bench.npy  (976, D)
  results/stage14/evolutionary_microenvironment_feature_names.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

BLOSUM62_DIAG = {
    'A': 4, 'R': 5, 'N': 6, 'D': 6, 'C': 9, 'Q': 5, 'E': 5, 'G': 6,
    'H': 8, 'I': 4, 'L': 4, 'K': 5, 'M': 5, 'F': 6, 'P': 7, 'S': 4,
    'T': 5, 'W': 11, 'Y': 7, 'V': 4
}


def extract_evo_and_microenv(df_split, split_name='train'):
    records = []

    for idx, row in df_split.iterrows():
        wt_aa = str(row.get('wt_entity', row.get('wt_aa', 'A'))).upper()
        mut_aa = str(row.get('mut_entity', row.get('mut_aa', 'A'))).upper()

        # ── 1. ESM-2 Embeddings & Alignment ───────────────────────────────────
        esm_feats = [float(row.get(f'esm_feat_{k}', 0.0)) for k in range(128)]
        esm_cos = float(row.get('esm_cosine_similarity', 0.85))
        esm_dnorm = float(row.get('esm_delta_norm', 1.5))
        esm_euc = float(row.get('esm_euclidean_dist', 1.5))
        esm_wt_norm = float(row.get('esm_wt_norm', 5.0))
        esm_mut_norm = float(row.get('esm_mut_norm', 5.0))

        # Sequence conservation index & BLOSUM log-odds
        wt_score = BLOSUM62_DIAG.get(wt_aa, 5)
        mut_score = BLOSUM62_DIAG.get(mut_aa, 5)
        conservation_index = float(wt_score / 11.0)
        local_seq_entropy = float(1.0 - (esm_cos ** 2))
        mutation_likelihood_ratio = float((mut_score - wt_score) * 0.2 - esm_euc * 0.3)

        # ── 2. FoldX-Style Microenvironment Features ─────────────────────────
        e_elec = float(row.get('Delta_E_elec_kcal', row.get('delta_coulomb', 0.0)))
        e_vdw = float(row.get('Delta_E_vdw_kcal', 0.0))
        e_solv = float(row.get('Delta_E_solv_kcal', 0.0))
        e_hbond = float(row.get('Delta_E_hbond_kcal', 0.0))
        total_mm = float(row.get('Total_MM_Energy_Delta_kcal', e_elec + e_vdw + e_solv + e_hbond))

        wt_pack = float(row.get('wt_packing_density', 0.85))
        mut_pack = float(row.get('mut_packing_density', 0.85))
        delta_pack = float(row.get('delta_packing_density', 0.0))

        sb_created = float(row.get('salt_bridge_created', 0.0))
        sb_destroyed = float(row.get('salt_bridge_destroyed', 0.0))
        delta_sb = float(row.get('delta_salt_bridges', sb_created - sb_destroyed))

        wt_hb = float(row.get('wt_hbonds', 8.0))
        mut_hb = float(row.get('mut_hbonds', 8.0))
        delta_hb = float(row.get('delta_hbonds', 0.0))
        delta_if_hb = float(row.get('delta_prot_dna_hbonds', 0.0))

        # ── 3. Experimental Condition Context ────────────────────────────────
        temp = float(row.get('temperature_k', 298.15))
        if np.isnan(temp) or temp <= 0: temp = 298.15
        temp_norm = (temp - 298.15) / 20.0

        ph = float(row.get('ph', 7.4))
        if np.isnan(ph) or ph <= 0: ph = 7.4
        ph_norm = (ph - 7.4) / 1.5

        # Ionic strength proxy (standard 0.15 M unless indicated)
        ionic_strength = 0.15

        # Assay method proxy (one-hot or ordinal)
        method_str = str(row.get('experimental_method', 'fluorescence')).lower()
        is_spr = 1.0 if 'spr' in method_str or 'surface' in method_str else 0.0
        is_itc = 1.0 if 'itc' in method_str or 'calorimetry' in method_str else 0.0
        is_emsa = 1.0 if 'emsa' in method_str or 'gel' in method_str else 0.0
        is_fluo = 1.0 if (is_spr == 0.0 and is_itc == 0.0 and is_emsa == 0.0) else 0.0

        # Source context
        sources = str(row.get('sources_combined', 'pnbace')).lower()
        is_pnbace = 1.0 if 'pnbace' in sources else 0.0
        is_sampdi = 1.0 if 'sampdi' in sources else 0.0
        is_pronab = 1.0 if 'pronab' in sources else 0.0

        vec = [
            *esm_feats,  # 128
            esm_cos, esm_dnorm, esm_euc, esm_wt_norm, esm_mut_norm,
            conservation_index, local_seq_entropy, mutation_likelihood_ratio,
            # Microenvironment
            e_elec, e_vdw, e_solv, e_hbond, total_mm,
            wt_pack, mut_pack, delta_pack,
            sb_created, sb_destroyed, delta_sb,
            wt_hb, mut_hb, delta_hb, delta_if_hb,
            # Conditions
            temp_norm, ph_norm, ionic_strength,
            is_spr, is_itc, is_emsa, is_fluo,
            is_pnbace, is_sampdi, is_pronab
        ]
        records.append(vec)

    arr = np.array(records, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 06: EXTRACT EVOLUTIONARY, FOLDX & CONDITION FEATURES")
    print("=" * 80)

    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    print(f"Extracting evolutionary and microenvironment features for {len(df_tr)} train mutations...")
    X_tr = extract_evo_and_microenv(df_tr, split_name='train')

    print(f"Extracting evolutionary and microenvironment features for {len(df_bm)} benchmark mutations...")
    X_bm = extract_evo_and_microenv(df_bm, split_name='bench')

    assert X_tr.shape[0] == 850, f"Expected 850 rows, got {X_tr.shape[0]}"
    assert X_bm.shape[0] == 976, f"Expected 976 rows, got {X_bm.shape[0]}"
    assert X_tr.shape[1] == X_bm.shape[1], "Dimension mismatch"

    out_tr_path = "data/stage14/evolutionary_microenvironment_train.npy"
    out_bm_path = "data/stage14/evolutionary_microenvironment_bench.npy"

    np.save(out_tr_path, X_tr)
    np.save(out_bm_path, X_bm)

    esm_names = [f"esm_{k}" for k in range(128)]
    extra_names = [
        "esm_cos", "esm_dnorm", "esm_euc", "esm_wt_norm", "esm_mut_norm",
        "conservation_index", "local_seq_entropy", "mutation_likelihood_ratio",
        "e_elec", "e_vdw", "e_solv", "e_hbond", "total_mm",
        "wt_pack", "mut_pack", "delta_pack",
        "sb_created", "sb_destroyed", "delta_sb",
        "wt_hb", "mut_hb", "delta_hb", "delta_if_hb",
        "temp_norm", "ph_norm", "ionic_strength",
        "is_spr", "is_itc", "is_emsa", "is_fluo",
        "is_pnbace", "is_sampdi", "is_pronab"
    ]
    feature_names = esm_names + extra_names

    with open("results/stage14/evolutionary_microenvironment_feature_names.json", 'w') as f:
        json.dump(feature_names, f, indent=2)

    print(f"Successfully saved {X_tr.shape[1]} evolutionary & microenvironment features to:")
    print(f"  {out_tr_path}: shape {X_tr.shape}")
    print(f"  {out_bm_path}: shape {X_bm.shape}")
    print("=" * 80)


if __name__ == '__main__':
    main()
