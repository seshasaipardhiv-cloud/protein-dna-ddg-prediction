"""
01_dataset_builder.py  — Stage 3 Joint Fusion
Builds the unified dataset foundation for Stage 3 training and evaluation.

Outputs:
  results/stage3/train_manifest.parquet
  results/stage3/val_manifest.parquet
  results/stage3/benchmark_manifest.parquet
  results/stage3/feature_registry.json
  results/stage3/split_folds.parquet
"""

import os, sys, json, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

OUT_DIR = "results/stage3"
os.makedirs(OUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD STAGE 2 REPRESENTATIONS
# ──────────────────────────────────────────────────────────────────────────────

def load_protein():
    df = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    assert "is_benchmark" in df.columns
    return df

def load_dna():
    df = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")
    return df

def load_interaction():
    df = pd.read_parquet("data/unified_2026/stage2/interaction/interaction_features.parquet")
    return df

def load_joint_delta():
    df = pd.read_parquet("data/unified_2026/stage2/joint_delta/joint_delta_features.parquet")
    return df

def load_weights():
    df = pd.read_parquet("data/unified_2026/stage2/manifests/experimental_uncertainty_weights.parquet")
    return df.set_index("mutation_id")

# ──────────────────────────────────────────────────────────────────────────────
# 2. FEATURE REGISTRY — classify all numeric columns
# ──────────────────────────────────────────────────────────────────────────────

META_COLS = {
    "canonical_mutation_key","biological_mutation_key","mutation_class","mutation_type",
    "pdb_id","chain_id","partner_chain_ids","mutation_canonical","wt_entity","pos","mut_entity",
    "mutation_id","complex_id","interaction_id","is_benchmark","dataset_tier","sources_combined",
    "datasets_combined","pmids_combined","experimental_method","protein_chain_set","dna_chain_set",
    "source_id","quality_tier","is_available_locally","has_experimental_structure","has_interface_contacts",
    "derived_dG_status","has_affinity_label","has_measurement_conflict","observation_count",
    "num_observations","normalized_ddg_median","normalized_ddg_mean","normalized_ddg_std",
    "normalized_ddg_mad","normalized_ddg_range","temperature_k","ph","pos_x","pos_y",
    "pdb_id_x","pdb_id_y","chain_id_x","chain_id_y","file_size_bytes","atom_count","interface_quality_flag",
    "experimental_dg_kcal_mol","dg_standard_state","standardized_delta_g_kcal_mol",
    "fold","partition","is_high_confidence"
}

TARGET_SUBSTRINGS = ["ddg","delta_g","binding_energy","normalized_ddg","experimental_dg"]
LEAKAGE_SAFEGUARD = {"normalized_ddg_median","normalized_ddg_mean","experimental_dg_kcal_mol",
                     "dg_standard_state","standardized_delta_g_kcal_mol"}

def classify_feature(col):
    """Returns: antisymmetric | symmetric | state_dependent | meta"""
    # Antisymmetric: features that flip sign when mutation direction reverses
    if any(col.startswith(p) for p in ["bio_delta_","delta_","Delta_"]) and not col.startswith("abs_"):
        return "antisymmetric"
    # Symmetric: absolute differences and counts
    if col.startswith("abs_") or col in ["contacts_lost","contacts_gained","hbond_lost","hbond_gained"]:
        return "symmetric"
    # State-dependent: WT or MUT single-state values
    if "_WT_" in col or "_MUT_" in col or col.startswith("E_elec_") or col.startswith("E_vdw_"):
        return "state_dependent"
    return "symmetric"

def build_feature_registry(prot, dna, inter, jd):
    registry = {}

    def process_matrix(df, name, key_prefix):
        num = df.select_dtypes(include=[np.number]).columns
        for col in num:
            if col in META_COLS or col in LEAKAGE_SAFEGUARD:
                continue
            if any(s in col.lower() for s in TARGET_SUBSTRINGS):
                continue
            ftype = classify_feature(col)
            registry[f"{key_prefix}__{col}"] = {
                "matrix": name, "column": col,
                "feature_type": ftype,
                "include_stage3": True
            }

    process_matrix(prot, "protein", "P")
    process_matrix(dna,  "dna",     "D")
    process_matrix(inter,"interaction","I")
    process_matrix(jd,   "joint_delta","J")

    return registry

# ──────────────────────────────────────────────────────────────────────────────
# 3. SPLIT CONSTRUCTION — Strict 5-fold PDB GroupKFold
# ──────────────────────────────────────────────────────────────────────────────

def build_splits(prot_train, weights_df):
    """5-fold PDB GroupKFold on the 850 protein training mutations."""
    gkf = GroupKFold(n_splits=5)
    groups = prot_train["pdb_id"].values
    indices = np.arange(len(prot_train))

    rows = []
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(indices, groups=groups)):
        for i in tr_idx:
            rows.append({"fold": fold, "split": "train",
                         "mutation_id": prot_train.iloc[i]["mutation_id"],
                         "pdb_id": prot_train.iloc[i]["pdb_id"]})
        for i in val_idx:
            rows.append({"fold": fold, "split": "val",
                         "mutation_id": prot_train.iloc[i]["mutation_id"],
                         "pdb_id": prot_train.iloc[i]["pdb_id"]})

    df_splits = pd.DataFrame(rows)

    # Verify no PDB leakage across folds
    for fold in range(5):
        tr_pdbs = set(df_splits[(df_splits.fold==fold) & (df_splits.split=="train")]["pdb_id"])
        va_pdbs = set(df_splits[(df_splits.fold==fold) & (df_splits.split=="val")]["pdb_id"])
        overlap = tr_pdbs & va_pdbs
        assert len(overlap) == 0, f"Fold {fold}: PDB overlap! {overlap}"

    return df_splits

# ──────────────────────────────────────────────────────────────────────────────
# 4. FEATURE MATRIX PREPARATION
# ──────────────────────────────────────────────────────────────────────────────

def get_protein_feature_cols(df):
    num = set(df.select_dtypes(include=[np.number]).columns)
    skip = META_COLS | LEAKAGE_SAFEGUARD
    leak_check = TARGET_SUBSTRINGS
    cols = [c for c in df.columns if c in num and c not in skip
            and not any(s in c.lower() for s in leak_check)]
    # Group by block
    bio  = sorted([c for c in cols if c.startswith("bio_")])
    esm  = sorted([c for c in cols if c.startswith("esm_")])
    topo = sorted([c for c in cols if c.startswith("topo_")])
    other= sorted([c for c in cols if not any(c.startswith(p) for p in ["bio_","esm_","topo_"])])
    return {"bio": bio, "esm": esm, "topo": topo, "other": other,
            "all": bio + esm + topo + other}

def get_joint_delta_cols(df):
    num = set(df.select_dtypes(include=[np.number]).columns)
    skip = META_COLS | LEAKAGE_SAFEGUARD
    leak_check = TARGET_SUBSTRINGS
    cols = [c for c in df.columns if c in num and c not in skip
            and not any(s in c.lower() for s in leak_check)]
    delta= sorted([c for c in cols if "Delta" in c or "delta" in c or "lost" in c or "gained" in c])
    energy=sorted([c for c in cols if "E_elec" in c or "E_vdw" in c or "E_solv" in c or "E_hbond" in c or "Total_MM" in c])
    struct=sorted([c for c in cols if "rmsd" in c or "clash" in c or "bond_geom" in c])
    bio   =sorted([c for c in cols if c.startswith("bio_")])
    topo  =sorted([c for c in cols if c.startswith("topo_")])
    return {"delta": delta, "energy": energy, "struct": struct, "bio": bio, "topo": topo,
            "all": cols}

def get_dna_feature_cols(df):
    num = set(df.select_dtypes(include=[np.number]).columns)
    skip = META_COLS | LEAKAGE_SAFEGUARD
    leak_check = TARGET_SUBSTRINGS
    cols = [c for c in df.columns if c in num and c not in skip
            and not any(s in c.lower() for s in leak_check)]
    dna_feat = sorted([c for c in cols if c.startswith("dna_feat_")])
    bio      = sorted([c for c in cols if c.startswith("bio_")])
    other    = sorted([c for c in cols if c not in dna_feat + bio])
    return {"dna_feat": dna_feat, "bio": bio, "other": other,
            "all": dna_feat + bio + other}

def get_interaction_cols(df):
    num = set(df.select_dtypes(include=[np.number]).columns)
    skip = META_COLS | LEAKAGE_SAFEGUARD
    # Extra leak exclusions for interaction
    inter_leak = {"experimental_dg_kcal_mol","dg_standard_state","standardized_delta_g_kcal_mol"}
    cols = [c for c in df.columns if c in num and c not in skip and c not in inter_leak
            and not any(s in c.lower() for s in TARGET_SUBSTRINGS)]
    return {"all": sorted(cols)}

# ──────────────────────────────────────────────────────────────────────────────
# 5. MAIN BUILD FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=== [STAGE 3 - 01] Dataset Builder ===")

    prot = load_protein()
    dna  = load_dna()
    inter= load_interaction()
    jd   = load_joint_delta()
    weights_df = load_weights()

    print(f"  Protein: {prot.shape} (train={int((~prot.is_benchmark).sum())}, bench={int(prot.is_benchmark.sum())})")
    print(f"  DNA:     {dna.shape}")
    print(f"  Inter:   {inter.shape} (labeled={int(inter.has_affinity_label.sum())})")
    print(f"  JointD:  {jd.shape}  (train={int((~jd.is_benchmark).sum())}, bench={int(jd.is_benchmark.sum())})")

    # Separate train / benchmark for protein (primary task)
    prot_train = prot[~prot.is_benchmark].copy().reset_index(drop=True)
    prot_bench = prot[prot.is_benchmark].copy().reset_index(drop=True)

    jd_train = jd[~jd.is_benchmark].copy().reset_index(drop=True)
    jd_bench = jd[jd.is_benchmark].copy().reset_index(drop=True)

    # Attach uncertainty weights to protein train
    prot_train["sample_weight"] = prot_train["mutation_id"].map(
        lambda m: weights_df.loc[m, "sample_weight"] if m in weights_df.index else 1.0
    )
    prot_train["has_conflict"] = prot_train["mutation_id"].map(
        lambda m: bool(weights_df.loc[m, "has_measurement_conflict"]) if m in weights_df.index else False
    )

    # ── Build feature column groups ──
    prot_feats = get_protein_feature_cols(prot)
    jd_feats   = get_joint_delta_cols(jd)
    dna_feats  = get_dna_feature_cols(dna)
    inter_feats= get_interaction_cols(inter)

    print(f"\n  Protein feature groups:")
    for k, v in prot_feats.items():
        if k != "all":
            print(f"    {k}: {len(v)} cols")
    print(f"    TOTAL: {len(prot_feats['all'])}")

    print(f"  JointDelta feature groups:")
    for k, v in jd_feats.items():
        if k != "all":
            print(f"    {k}: {len(v)} cols")
    print(f"    TOTAL: {len(jd_feats['all'])}")

    print(f"  DNA feature groups:  all={len(dna_feats['all'])}")
    print(f"  Interaction feature groups: all={len(inter_feats['all'])}")

    # ── Merge protein + joint_delta for the unified representation ──
    # Both share mutation_id and pdb_id — merge on mutation_id
    jd_cols = ["mutation_id"] + [c for c in jd_feats["all"] if c not in prot.columns]
    jd_train_slim = jd_train[["mutation_id"] + [c for c in jd_feats["all"] if c in jd_train.columns]].copy()
    jd_bench_slim = jd_bench[["mutation_id"] + [c for c in jd_feats["all"] if c in jd_bench.columns]].copy()

    unified_train = prot_train.merge(jd_train_slim, on="mutation_id", how="left", suffixes=("","_jd"))
    unified_bench = prot_bench.merge(jd_bench_slim, on="mutation_id", how="left", suffixes=("","_jd"))

    print(f"\n  Unified train: {unified_train.shape}")
    print(f"  Unified bench: {unified_bench.shape}")

    # Verify zero benchmark label leakage
    bench_ids = set(prot_bench["mutation_id"])
    train_ids = set(prot_train["mutation_id"])
    assert len(bench_ids & train_ids) == 0, "CRITICAL: benchmark IDs in training set!"
    print("  ✅ Zero benchmark label leakage confirmed")

    # ── Build 5-fold split manifest ──
    splits_df = build_splits(prot_train, weights_df)
    print(f"\n  Split manifest: {splits_df.shape}")
    for fold in range(5):
        n_tr = int((splits_df.fold==fold) & (splits_df.split=="train")).sum() if False else \
               len(splits_df[(splits_df.fold==fold) & (splits_df.split=="train")])
        n_va = len(splits_df[(splits_df.fold==fold) & (splits_df.split=="val")])
        tr_pdbs = splits_df[(splits_df.fold==fold) & (splits_df.split=="train")]["pdb_id"].nunique()
        va_pdbs = splits_df[(splits_df.fold==fold) & (splits_df.split=="val")]["pdb_id"].nunique()
        print(f"    Fold {fold}: train={n_tr} ({tr_pdbs} PDBs)  val={n_va} ({va_pdbs} PDBs)")

    # ── Build feature registry ──
    registry = build_feature_registry(prot, dna, inter, jd)
    print(f"\n  Feature registry: {len(registry)} total feature slots")

    # All combined feature columns for the unified representation
    all_unified_cols = prot_feats["all"] + [c for c in jd_feats["all"]
                                             if c not in prot_feats["all"] and c in unified_train.columns]
    all_unified_cols = [c for c in all_unified_cols
                        if c in unified_train.columns and c not in META_COLS and c not in LEAKAGE_SAFEGUARD]
    print(f"  Unified feature columns (protein + joint_delta): {len(all_unified_cols)}")

    # ── Data quality check ──
    missing_pct = unified_train[all_unified_cols].isnull().mean().sort_values(ascending=False)
    high_missing = missing_pct[missing_pct > 0.3]
    if len(high_missing) > 0:
        print(f"\n  ⚠ Columns with >30% missing: {len(high_missing)}")
    else:
        print("  ✅ No columns with >30% missing values in training set")

    # ── Hash verification of Stage 1.1 / Stage 2 inputs ──
    def file_hash(path):
        h = hashlib.md5()
        with open(path, "rb") as f:
            h.update(f.read())
        return h.hexdigest()

    stage2_files = {
        "protein": "data/unified_2026/stage2/protein/protein_mutation_features.parquet",
        "dna":     "data/unified_2026/stage2/dna/dna_mutation_features.parquet",
        "inter":   "data/unified_2026/stage2/interaction/interaction_features.parquet",
        "joint_delta": "data/unified_2026/stage2/joint_delta/joint_delta_features.parquet",
    }
    input_hashes = {k: file_hash(v) for k, v in stage2_files.items()}

    # ── Save all outputs ──
    unified_train.to_parquet(f"{OUT_DIR}/train_manifest.parquet", index=False)
    unified_bench.to_parquet(f"{OUT_DIR}/benchmark_manifest.parquet", index=False)
    splits_df.to_parquet(f"{OUT_DIR}/split_folds.parquet", index=False)

    # DNA and interaction manifests
    dna_train = dna[dna["dataset_tier"].isin(["Tier_A_Gold","Tier A","Tier_A","Gold"])].copy() if "dataset_tier" in dna.columns else dna.copy()
    dna_train.to_parquet(f"{OUT_DIR}/dna_train_manifest.parquet", index=False)
    inter_labeled = inter[inter["has_affinity_label"] == True].copy()
    inter_labeled.to_parquet(f"{OUT_DIR}/interaction_manifest.parquet", index=False)

    # Feature registry
    registry_out = {
        "protein_feature_groups": {k: v for k,v in prot_feats.items() if k != "all"},
        "protein_all_features": prot_feats["all"],
        "joint_delta_feature_groups": {k: v for k,v in jd_feats.items() if k != "all"},
        "joint_delta_all_features": jd_feats["all"],
        "dna_feature_groups": {k: v for k,v in dna_feats.items() if k != "all"},
        "dna_all_features": dna_feats["all"],
        "interaction_features": inter_feats["all"],
        "unified_all_features": all_unified_cols,
        "input_file_hashes": input_hashes,
        "n_protein_train": int(len(prot_train)),
        "n_protein_bench": int(len(prot_bench)),
        "n_dna_train": int(len(dna_train)),
        "n_interaction_labeled": int(len(inter_labeled)),
        "n_joint_train": int(len(jd_train)),
        "stage2_1_baseline_r": 0.4688,
        "stage2_1_baseline_r2": 0.1794,
        "stage2_1_baseline_mae": 0.7952,
    }

    with open(f"{OUT_DIR}/feature_registry.json", "w") as f:
        json.dump(registry_out, f, indent=2)

    print(f"\n  Saved:")
    print(f"    {OUT_DIR}/train_manifest.parquet  ({len(unified_train)} rows × {unified_train.shape[1]} cols)")
    print(f"    {OUT_DIR}/benchmark_manifest.parquet  ({len(unified_bench)} rows)")
    print(f"    {OUT_DIR}/split_folds.parquet  ({len(splits_df)} split assignments)")
    print(f"    {OUT_DIR}/dna_train_manifest.parquet  ({len(dna_train)} rows)")
    print(f"    {OUT_DIR}/interaction_manifest.parquet  ({len(inter_labeled)} rows)")
    print(f"    {OUT_DIR}/feature_registry.json  ({len(all_unified_cols)} unified features)")
    print("\n=== [01] Dataset Builder complete ===\n")

    return registry_out

if __name__ == "__main__":
    main()
