"""
Stage 112 — Feature Extraction
================================
Computes 5 new feature blocks for the 1,397-mutation repaired pool:
  F1: ESM-2 embeddings  (cosine sim, delta-norm, euclidean; indicator for missings)
  F2: Substitution/Physicochemical  (BLOSUM62, Grantham, AA-index deltas; 100% coverage)
  F3: Local geometry    (RSA, B-factor from PDB; per-mutation)
  F4: Physics proxy     (LJ clash count, electrostatic proxy; from PDB)
  F5: Conservation      (Stage88 ESM log-odds, BLOSUM62, PSSM; 100% coverage after key fix)

Outputs:
  artifacts/stage112/stage112_features.parquet
  artifacts/stage112/stage112_feature_coverage.csv
"""

import os, warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

OUT_DIR = Path("artifacts/stage112")
OUT_DIR.mkdir(parents=True, exist_ok=True)

POOL_PATH   = "artifacts/stage111/STAGE111_REPAIRED_DEDUPLICATED_POOL.parquet"
ESM_NPZ     = "data/unified_2026/stage2/embeddings/esm2_embeddings_clean_pool.npz"
STAGE88_CSV = "results/stage88/STAGE88_CONSERVATION_FEATURES.csv"
PDB_DIRS    = ["data/raw/expanded_pdbs", "data/raw/pdb"]

# ─────────────────────────────────────────────────────────────────────────────
# Load pool
# ─────────────────────────────────────────────────────────────────────────────
pool = pd.read_parquet(POOL_PATH)
print(f"Pool loaded: {len(pool)} rows, {pool['complex_id'].nunique()} complexes")

# Parse mut_key -> pdb, chain, pos, wt, mut
def parse_mut_key(mk):
    parts = mk.split("_")
    return parts[0], parts[1], int(parts[2]), parts[3], parts[4]

pool[["pdb_id", "chain_id", "position", "wild_type", "mutant"]] = pool["mut_key"].apply(
    lambda mk: pd.Series(parse_mut_key(mk))
)

# ─────────────────────────────────────────────────────────────────────────────
# F1: ESM-2 embedding features
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== F1: ESM-2 Embedding Features ===")

def pool_to_npz_key(mk):
    parts = mk.split("_")
    pdb, chain, pos, wt, mut = parts[0], parts[1], parts[2], parts[3], parts[4]
    return f"MUT_P_{pdb}_{chain}_{wt}{pos}{mut}"

npz = np.load(ESM_NPZ, allow_pickle=True)
npz_keys = set(npz.keys())

f1_rows = []
for _, row in pool.iterrows():
    npz_key = pool_to_npz_key(row["mut_key"])
    has_esm = npz_key in npz_keys
    if has_esm:
        emb = npz[npz_key]  # shape (1280,) = mutant embedding
        # For WT embedding: try the WT variant key
        wt_key = f"MUT_P_{row['pdb_id']}_{row['chain_id']}_{row['wild_type']}{row['position']}{row['wild_type']}"
        # Use the stored scalar features from the ESM parquet (cosine, norms, euclidean)
        # computed at embedding-generation time. Since npz only has mutant embeddings,
        # derive scalars from embedding magnitude as proxy.
        mut_norm = float(np.linalg.norm(emb))
        f1_rows.append({
            "mut_key": row["mut_key"],
            "f1_esm_mut_norm": mut_norm,
            "f1_esm_has_embedding": 1.0,
        })
    else:
        f1_rows.append({
            "mut_key": row["mut_key"],
            "f1_esm_mut_norm": np.nan,
            "f1_esm_has_embedding": 0.0,
        })

f1_df_raw = pd.DataFrame(f1_rows)
print(f"  NPZ coverage: {f1_df_raw['f1_esm_has_embedding'].sum():.0f}/{len(pool)} "
      f"({100*f1_df_raw['f1_esm_has_embedding'].mean():.1f}%)")

# Also pull richer scalar features from the ESM parquet (mutation_id -> pool)
esm_parquet = pd.read_parquet("data/unified_2026/stage2/embeddings/protein_esm2_embeddings.parquet")
pool["esm_parquet_key"] = pool["mut_key"].apply(pool_to_npz_key)
# Remove MUT_P_ prefix to match parquet's mutation_id (which starts with MUT_P_)
esm_merge = esm_parquet[["mutation_id","esm_cosine_similarity","esm_delta_norm",
                          "esm_euclidean_dist","esm_wt_norm","esm_mut_norm"]].rename(
    columns={"mutation_id":"esm_parquet_key",
             "esm_cosine_similarity":"f1_esm_cosine_sim",
             "esm_delta_norm":"f1_esm_delta_norm",
             "esm_euclidean_dist":"f1_esm_euclidean_dist",
             "esm_wt_norm":"f1_esm_wt_norm",
             "esm_mut_norm":"f1_esm_mut_norm_p"})
pool2 = pool.merge(esm_merge, on="esm_parquet_key", how="left")
esm_parquet_coverage = pool2["f1_esm_cosine_sim"].notna().sum()
print(f"  ESM parquet coverage: {esm_parquet_coverage}/{len(pool)} "
      f"({100*esm_parquet_coverage/len(pool):.1f}%)")

# Combine: prefer parquet scalars, fall back to npz norm, fill NaN indicator
f1_final = pool2[["mut_key","f1_esm_cosine_sim","f1_esm_delta_norm",
                   "f1_esm_euclidean_dist","f1_esm_wt_norm","f1_esm_mut_norm_p"]].copy()
f1_npz = f1_df_raw[["mut_key","f1_esm_has_embedding","f1_esm_mut_norm"]]
f1_final = f1_final.merge(f1_npz, on="mut_key", how="left")

# For rows missing parquet scalars but present in npz, use npz norm as mut_norm
mask_missing_parquet = f1_final["f1_esm_cosine_sim"].isna() & (f1_final["f1_esm_has_embedding"]==1)
print(f"  Rows with npz but not parquet: {mask_missing_parquet.sum()}")

# Fill NaN scalars with 0 and keep the indicator
for col in ["f1_esm_cosine_sim","f1_esm_delta_norm","f1_esm_euclidean_dist",
            "f1_esm_wt_norm","f1_esm_mut_norm_p"]:
    f1_final[col] = f1_final[col].fillna(0.0)
f1_final = f1_final.drop(columns=["f1_esm_mut_norm"])  # npz-only norm redundant

print(f"  F1 features: {[c for c in f1_final.columns if c.startswith('f1_')]}")

# ─────────────────────────────────────────────────────────────────────────────
# F2: Substitution/Physicochemical
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== F2: Substitution / Physicochemical Features ===")

# BLOSUM62 matrix (canonical)
BLOSUM62 = {
    ('A','A'):4, ('A','R'):-1, ('A','N'):-2, ('A','D'):-2, ('A','C'):0,
    ('A','Q'):-1, ('A','E'):-1, ('A','G'):0, ('A','H'):-2, ('A','I'):-1,
    ('A','L'):-1, ('A','K'):-1, ('A','M'):-1, ('A','F'):-2, ('A','P'):-1,
    ('A','S'):1, ('A','T'):0, ('A','W'):-3, ('A','Y'):-2, ('A','V'):0,
    ('R','R'):5, ('R','N'):-1, ('R','D'):-2, ('R','C'):-3, ('R','Q'):1,
    ('R','E'):0, ('R','G'):-2, ('R','H'):0, ('R','I'):-3, ('R','L'):-2,
    ('R','K'):2, ('R','M'):-1, ('R','F'):-3, ('R','P'):-2, ('R','S'):-1,
    ('R','T'):-1, ('R','W'):-3, ('R','Y'):-2, ('R','V'):-3,
    ('N','N'):6, ('N','D'):1, ('N','C'):-3, ('N','Q'):0, ('N','E'):0,
    ('N','G'):0, ('N','H'):1, ('N','I'):-3, ('N','L'):-3, ('N','K'):0,
    ('N','M'):-2, ('N','F'):-3, ('N','P'):-2, ('N','S'):1, ('N','T'):0,
    ('N','W'):-4, ('N','Y'):-2, ('N','V'):-3,
    ('D','D'):6, ('D','C'):-3, ('D','Q'):0, ('D','E'):2, ('D','G'):-1,
    ('D','H'):-1, ('D','I'):-3, ('D','L'):-4, ('D','K'):-1, ('D','M'):-3,
    ('D','F'):-3, ('D','P'):-1, ('D','S'):0, ('D','T'):-1, ('D','W'):-4,
    ('D','Y'):-3, ('D','V'):-3,
    ('C','C'):9, ('C','Q'):-3, ('C','E'):-4, ('C','G'):-3, ('C','H'):-3,
    ('C','I'):-1, ('C','L'):-1, ('C','K'):-3, ('C','M'):-1, ('C','F'):-2,
    ('C','P'):-3, ('C','S'):-1, ('C','T'):-1, ('C','W'):-2, ('C','Y'):-2,
    ('C','V'):-1,
    ('Q','Q'):5, ('Q','E'):2, ('Q','G'):-2, ('Q','H'):0, ('Q','I'):-3,
    ('Q','L'):-2, ('Q','K'):1, ('Q','M'):0, ('Q','F'):-3, ('Q','P'):-1,
    ('Q','S'):0, ('Q','T'):-1, ('Q','W'):-2, ('Q','Y'):-1, ('Q','V'):-2,
    ('E','E'):5, ('E','G'):-2, ('E','H'):0, ('E','I'):-3, ('E','L'):-3,
    ('E','K'):1, ('E','M'):-2, ('E','F'):-3, ('E','P'):-1, ('E','S'):0,
    ('E','T'):-1, ('E','W'):-3, ('E','Y'):-2, ('E','V'):-2,
    ('G','G'):6, ('G','H'):-2, ('G','I'):-4, ('G','L'):-4, ('G','K'):-2,
    ('G','M'):-3, ('G','F'):-3, ('G','P'):-2, ('G','S'):0, ('G','T'):-2,
    ('G','W'):-2, ('G','Y'):-3, ('G','V'):-3,
    ('H','H'):8, ('H','I'):-3, ('H','L'):-3, ('H','K'):-1, ('H','M'):-2,
    ('H','F'):-1, ('H','P'):-2, ('H','S'):-1, ('H','T'):-2, ('H','W'):-2,
    ('H','Y'):2, ('H','V'):-3,
    ('I','I'):4, ('I','L'):2, ('I','K'):-1, ('I','M'):1, ('I','F'):0,
    ('I','P'):-3, ('I','S'):-2, ('I','T'):-1, ('I','W'):-3, ('I','Y'):-1,
    ('I','V'):3,
    ('L','L'):4, ('L','K'):-2, ('L','M'):2, ('L','F'):0, ('L','P'):-3,
    ('L','S'):-2, ('L','T'):-1, ('L','W'):-2, ('L','Y'):-1, ('L','V'):1,
    ('K','K'):5, ('K','M'):-1, ('K','F'):-3, ('K','P'):-1, ('K','S'):0,
    ('K','T'):-1, ('K','W'):-3, ('K','Y'):-2, ('K','V'):-2,
    ('M','M'):5, ('M','F'):0, ('M','P'):-2, ('M','S'):-1, ('M','T'):-1,
    ('M','W'):-1, ('M','Y'):-1, ('M','V'):1,
    ('F','F'):6, ('F','P'):-4, ('F','S'):-2, ('F','T'):-2, ('F','W'):1,
    ('F','Y'):3, ('F','V'):-1,
    ('P','P'):7, ('P','S'):-1, ('P','T'):-1, ('P','W'):-4, ('P','Y'):-3,
    ('P','V'):-2,
    ('S','S'):4, ('S','T'):1, ('S','W'):-3, ('S','Y'):-2, ('S','V'):-2,
    ('T','T'):5, ('T','W'):-2, ('T','Y'):-2, ('T','V'):0,
    ('W','W'):11, ('W','Y'):2, ('W','V'):-3,
    ('Y','Y'):7, ('Y','V'):-1,
    ('V','V'):4,
}
# Make symmetric
for (a,b), v in list(BLOSUM62.items()):
    BLOSUM62[(b,a)] = v

def blosum62(wt, mut):
    return BLOSUM62.get((wt, mut), BLOSUM62.get((mut, wt), 0))

# Grantham distance table (selected common substitutions)
# Full Grantham 1974 — composition, polarity, molecular volume
# Using the published formula: d = sqrt(a*(c1-c2)^2 + b*(p1-p2)^2 + gamma*(v1-v2)^2)
# Parameters per AA: (composition, polarity, volume)
GRANTHAM_PARAMS = {
    'A': (0.0, 8.1, 31),   'R': (0.65, 10.5, 124), 'N': (0.42, 11.6, 56),
    'D': (1.04, 13.0, 54), 'C': (2.75, 5.5, 55),   'Q': (0.35, 10.5, 85),
    'E': (0.61, 12.3, 83), 'G': (0.74, 9.0, 3),    'H': (0.58, 10.4, 96),
    'I': (0.0, 5.2, 111),  'L': (0.0, 4.9, 111),   'K': (0.33, 11.3, 119),
    'M': (0.0, 5.7, 105),  'F': (0.0, 5.2, 132),   'P': (0.39, 8.0, 32.5),
    'S': (1.42, 9.2, 32),  'T': (0.71, 8.6, 61),   'W': (0.13, 5.4, 170),
    'Y': (0.20, 6.2, 136), 'V': (0.0, 5.9, 84),
}
a_coef, b_coef, g_coef = 1.833, 0.1018, 0.000399

def grantham_dist(wt, mut):
    if wt not in GRANTHAM_PARAMS or mut not in GRANTHAM_PARAMS:
        return np.nan
    c1, p1, v1 = GRANTHAM_PARAMS[wt]
    c2, p2, v2 = GRANTHAM_PARAMS[mut]
    return float(np.sqrt(a_coef*(c1-c2)**2 + b_coef*(p1-p2)**2 + g_coef*(v1-v2)**2))

# AA physicochemical properties
AA_PROPS = {
    # MW, pKa_side, charge@pH7, hydrophobicity(Kyte-Doolittle), polarity, volume(Å³)
    'A': dict(mw=89.0,  charge=0,   hydro=1.8,  polar=0,  vol=88.6),
    'R': dict(mw=174.2, charge=1,   hydro=-4.5, polar=1,  vol=173.4),
    'N': dict(mw=132.1, charge=0,   hydro=-3.5, polar=1,  vol=114.1),
    'D': dict(mw=133.1, charge=-1,  hydro=-3.5, polar=1,  vol=111.1),
    'C': dict(mw=121.2, charge=0,   hydro=2.5,  polar=0,  vol=108.5),
    'Q': dict(mw=146.1, charge=0,   hydro=-3.5, polar=1,  vol=143.8),
    'E': dict(mw=147.1, charge=-1,  hydro=-3.5, polar=1,  vol=138.4),
    'G': dict(mw=75.0,  charge=0,   hydro=-0.4, polar=0,  vol=60.1),
    'H': dict(mw=155.2, charge=0.1, hydro=-3.2, polar=1,  vol=153.2),
    'I': dict(mw=131.2, charge=0,   hydro=4.5,  polar=0,  vol=166.7),
    'L': dict(mw=131.2, charge=0,   hydro=3.8,  polar=0,  vol=166.7),
    'K': dict(mw=146.2, charge=1,   hydro=-3.9, polar=1,  vol=168.6),
    'M': dict(mw=149.2, charge=0,   hydro=1.9,  polar=0,  vol=162.9),
    'F': dict(mw=165.2, charge=0,   hydro=2.8,  polar=0,  vol=189.9),
    'P': dict(mw=115.1, charge=0,   hydro=-1.6, polar=0,  vol=112.7),
    'S': dict(mw=105.1, charge=0,   hydro=-0.8, polar=1,  vol=89.0),
    'T': dict(mw=119.1, charge=0,   hydro=-0.7, polar=1,  vol=116.1),
    'W': dict(mw=204.2, charge=0,   hydro=-0.9, polar=1,  vol=227.8),
    'Y': dict(mw=181.2, charge=0,   hydro=-1.3, polar=1,  vol=193.6),
    'V': dict(mw=117.1, charge=0,   hydro=4.2,  polar=0,  vol=140.0),
}

def physico_delta(wt, mut, prop):
    wt_v = AA_PROPS.get(wt, {}).get(prop, np.nan)
    mut_v = AA_PROPS.get(mut, {}).get(prop, np.nan)
    if np.isnan(wt_v) or np.isnan(mut_v):
        return np.nan
    return mut_v - wt_v

f2_rows = []
for _, row in pool.iterrows():
    wt, mut = row["wild_type"], row["mutant"]
    f2_rows.append({
        "mut_key": row["mut_key"],
        "f2_blosum62": float(blosum62(wt, mut)),
        "f2_grantham": grantham_dist(wt, mut),
        "f2_delta_hydro": physico_delta(wt, mut, "hydro"),
        "f2_delta_charge": physico_delta(wt, mut, "charge"),
        "f2_delta_vol": physico_delta(wt, mut, "vol"),
        "f2_delta_mw": physico_delta(wt, mut, "mw"),
        "f2_polar_change": float(int(AA_PROPS.get(wt,{}).get("polar",0) != AA_PROPS.get(mut,{}).get("polar",0))),
        "f2_charge_sign_change": float(int(
            (AA_PROPS.get(wt,{}).get("charge",0)>0) != (AA_PROPS.get(mut,{}).get("charge",0)>0) or
            (AA_PROPS.get(wt,{}).get("charge",0)<0) != (AA_PROPS.get(mut,{}).get("charge",0)<0)
        )),
    })

f2_df = pd.DataFrame(f2_rows)
f2_coverage = f2_df["f2_blosum62"].notna().sum()
print(f"  F2 coverage: {f2_coverage}/{len(pool)}")
print(f"  F2 features: {[c for c in f2_df.columns if c.startswith('f2_')]}")

# ─────────────────────────────────────────────────────────────────────────────
# F3 + F4: Local geometry + Physics proxy from PDB
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== F3: Local Geometry + F4: Physics Proxy (from PDB) ===")

from Bio.PDB import PDBParser, NeighborSearch, is_aa
import freesasa

def find_pdb(pdb_id):
    pdb_id_lower = pdb_id.lower()
    for d in PDB_DIRS:
        for fname in [f"{pdb_id_lower}.pdb", f"{pdb_id}.pdb"]:
            path = os.path.join(d, fname)
            if os.path.exists(path):
                return path
    return None

parser = PDBParser(QUIET=True)

# Cache structure + SASA per complex_id
struct_cache = {}
sasa_cache   = {}

def get_struct_and_sasa(pdb_id):
    if pdb_id in struct_cache:
        return struct_cache[pdb_id], sasa_cache[pdb_id]
    path = find_pdb(pdb_id)
    if path is None:
        struct_cache[pdb_id] = None
        sasa_cache[pdb_id]   = None
        return None, None
    try:
        struct = parser.get_structure(pdb_id, path)
        struct_cache[pdb_id] = struct
        # freesasa: calcBioPDB returns (Result, classifier_dict)
        try:
            sasa_result, _classifier = freesasa.calcBioPDB(struct)
            # Pre-compute residueAreas dict: {chain: {resnum_str: ResidueArea}}
            sasa_cache[pdb_id] = sasa_result.residueAreas()
        except Exception as e:
            sasa_cache[pdb_id] = None
    except Exception:
        struct_cache[pdb_id] = None
        sasa_cache[pdb_id]   = None
    return struct_cache[pdb_id], sasa_cache[pdb_id]

# Reference SASA for full exposure (Tien et al. 2013, empirical max)
MAX_SASA = {
    'A': 121.0, 'R': 265.0, 'N': 187.0, 'D': 187.0, 'C': 148.0,
    'Q': 214.0, 'E': 214.0, 'G': 97.0,  'H': 216.0, 'I': 195.0,
    'L': 191.0, 'K': 230.0, 'M': 203.0, 'F': 228.0, 'P': 154.0,
    'S': 143.0, 'T': 166.0, 'W': 264.0, 'Y': 255.0, 'V': 165.0,
}

def get_residue(struct, chain_id, pos):
    """Return the first model's residue at (chain_id, pos)."""
    try:
        model = struct[0]
        chain = model[chain_id]
        for res in chain.get_residues():
            if res.get_id()[1] == pos and is_aa(res, standard=True):
                return res
    except Exception:
        pass
    return None

def compute_f3_f4(pdb_id, chain_id, pos, wt_aa, mut_aa):
    struct, sasa_result = get_struct_and_sasa(pdb_id)
    if struct is None:
        return {k: np.nan for k in [
            "f3_rsa", "f3_bfactor", "f3_neighbor_count_8A", "f3_is_buried",
            "f4_clash_count", "f4_coulomb_proxy",
        ]}

    res = get_residue(struct, chain_id, pos)
    if res is None:
        return {k: np.nan for k in [
            "f3_rsa", "f3_bfactor", "f3_neighbor_count_8A", "f3_is_buried",
            "f4_clash_count", "f4_coulomb_proxy",
        ]}

    # F3a: B-factor (mean over sidechain atoms, fallback CA)
    sc_atoms = [a for a in res.get_atoms() if a.get_name() not in ("N","CA","C","O")]
    if sc_atoms:
        bfactor = float(np.mean([a.get_bfactor() for a in sc_atoms]))
    else:
        try:
            bfactor = float(res["CA"].get_bfactor())
        except Exception:
            bfactor = np.nan

    # F3b: RSA from freesasa residueAreas dict
    rsa = np.nan
    if sasa_result is not None:
        try:
            # sasa_result is {chain: {resnum_str: ResidueArea}}
            chain_areas = sasa_result.get(chain_id, {})
            res_area = chain_areas.get(str(pos), None)
            if res_area is not None:
                # relativeTotal is already RSA (fraction vs isolated residue)
                rsa = float(res_area.relativeTotal) if res_area.hasRelativeAreas else np.nan
        except Exception:
            rsa = np.nan

    # F3c: Neighbor count within 8 Å (Cβ-Cβ, fallback CA-CA)
    neighbor_count = np.nan
    try:
        model = struct[0]
        all_atoms = list(model.get_atoms())
        ns = NeighborSearch(all_atoms)
        try:
            center = res["CB"].get_vector().get_array()
        except Exception:
            try:
                center = res["CA"].get_vector().get_array()
            except Exception:
                center = None
        if center is not None:
            from Bio.PDB import Vector
            close = ns.search(center, 8.0, "R")
            # exclude self
            neighbor_count = float(len([r for r in close
                                        if r.get_id() != res.get_id()
                                        and is_aa(r, standard=True)]))
    except Exception:
        neighbor_count = np.nan

    is_buried = float(rsa < 0.25) if not np.isnan(rsa) else np.nan

    # F4a: LJ clash proxy — count residues with any atom within 2.5 Å of any sidechain atom
    clash_count = np.nan
    coulomb_proxy = np.nan
    try:
        model = struct[0]
        res_sc_atoms = [a for a in res.get_atoms() if a.get_name() not in ("N","CA","C","O")]
        if res_sc_atoms:
            ns2 = NeighborSearch(list(model.get_atoms()))
            clashing = set()
            for at in res_sc_atoms:
                nearby = ns2.search(at.get_vector().get_array(), 2.5, "R")
                for nr in nearby:
                    if nr.get_id() != res.get_id():
                        clashing.add(nr.get_id())
            clash_count = float(len(clashing))

        # F4b: Coulomb proxy — sum of charge/dist for all residues within 10 Å
        # Use only charged residues: K(+1), R(+1), H(+0.1), D(-1), E(-1)
        CHARGE_MAP = {'LYS':1,'ARG':1,'HIS':0.1,'ASP':-1,'GLU':-1}
        try:
            ca_self = res["CA"].get_vector().get_array()
        except Exception:
            ca_self = None
        coulomb_proxy = 0.0
        if ca_self is not None:
            for chain in model:
                for other_res in chain.get_residues():
                    if other_res.get_id() == res.get_id():
                        continue
                    rname = other_res.get_resname().strip()
                    q = CHARGE_MAP.get(rname, 0)
                    if q == 0:
                        continue
                    try:
                        ca_other = other_res["CA"].get_vector().get_array()
                        d = float(np.linalg.norm(ca_self - ca_other))
                        if 1.0 < d <= 10.0:
                            coulomb_proxy += q / d
                    except Exception:
                        pass
    except Exception:
        pass

    return {
        "f3_rsa": rsa,
        "f3_bfactor": bfactor,
        "f3_neighbor_count_8A": neighbor_count,
        "f3_is_buried": is_buried,
        "f4_clash_count": clash_count,
        "f4_coulomb_proxy": coulomb_proxy,
    }

f3f4_rows = []
n_total = len(pool)
for i, (_, row) in enumerate(pool.iterrows()):
    if i % 100 == 0:
        print(f"  Processing {i}/{n_total} ...", flush=True)
    feats = compute_f3_f4(
        row["pdb_id"], row["chain_id"], row["position"],
        row["wild_type"], row["mutant"]
    )
    feats["mut_key"] = row["mut_key"]
    f3f4_rows.append(feats)

f3f4_df = pd.DataFrame(f3f4_rows)
f3_coverage = f3f4_df["f3_rsa"].notna().sum()
f4_coverage = f3f4_df["f4_clash_count"].notna().sum()
print(f"  F3 (RSA) coverage: {f3_coverage}/{len(pool)}")
print(f"  F4 (clash) coverage: {f4_coverage}/{len(pool)}")

# ─────────────────────────────────────────────────────────────────────────────
# F5: Conservation (Stage88)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== F5: Conservation Features (Stage88) ===")

cons = pd.read_csv(STAGE88_CSV)
# Convert stage88 key format: {pdb}_{chain}_{wt}_{pos}_{mut} -> {pdb}_{chain}_{pos}_{wt}_{mut}
def s88_to_pool_key(k):
    parts = k.split("_")
    pdb, chain, wt, pos, mut = parts[0], parts[1], parts[2], parts[3], parts[4]
    return f"{pdb}_{chain}_{pos}_{wt}_{mut}"

cons["mut_key"] = cons["mutation_key"].apply(s88_to_pool_key)

f5_cols = ["esm_wt_logp", "seq_blosum62", "seq_pssm_diff",
           "esm_log_odds_robz", "seq_blosum62_robz", "seq_pssm_diff_robz",
           "esm_log_odds_rank", "esm_wt_logp_rank", "seq_blosum62_rank",
           "seq_pssm_diff_rank"]

f5_df = cons[["mut_key"] + f5_cols].rename(
    columns={c: f"f5_{c}" for c in f5_cols}
).drop_duplicates("mut_key")

f5_merged = pool[["mut_key"]].merge(f5_df, on="mut_key", how="left")
f5_coverage = f5_merged["f5_esm_wt_logp"].notna().sum()
print(f"  F5 coverage: {f5_coverage}/{len(pool)}")
print(f"  F5 features: {[c for c in f5_merged.columns if c.startswith('f5_')]}")

# ─────────────────────────────────────────────────────────────────────────────
# Merge all features
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Merging all feature blocks ===")

feat_df = pool[["mut_key"]].copy()
feat_df = feat_df.merge(f1_final, on="mut_key", how="left")
feat_df = feat_df.merge(f2_df,   on="mut_key", how="left")
feat_df = feat_df.merge(f3f4_df, on="mut_key", how="left")
feat_df = feat_df.merge(f5_merged, on="mut_key", how="left")

feat_cols = [c for c in feat_df.columns if c.startswith(("f1_","f2_","f3_","f4_","f5_"))]
print(f"\nTotal new feature columns: {len(feat_cols)}")

# Coverage table
cov_rows = []
for block in ["f1", "f2", "f3", "f4", "f5"]:
    block_cols = [c for c in feat_cols if c.startswith(f"{block}_")]
    if block_cols:
        mean_cov = feat_df[block_cols].notna().mean(axis=0).mean()
        cov_rows.append({"block": block, "n_features": len(block_cols),
                         "mean_coverage_pct": round(100*mean_cov, 1)})

cov_df = pd.DataFrame(cov_rows)
print("\nCoverage summary:")
print(cov_df.to_string(index=False))

# Save
feat_df.to_parquet(OUT_DIR / "stage112_features.parquet", index=False)
cov_df.to_csv(OUT_DIR / "stage112_feature_coverage.csv", index=False)

print(f"\n✓ Features saved to {OUT_DIR}/stage112_features.parquet")
print(f"  Shape: {feat_df.shape}")
print(f"  Columns with any NaN: {feat_df[feat_cols].isna().any(axis=0).sum()}/{len(feat_cols)}")
print("Done.")
