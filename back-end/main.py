"""
Protein-DNA 3D Structural Perturbation Explorer — FastAPI Backend

Authoritative scientific backend for interactive 3D molecular exploration.
Serves:
  - Real atomic structure fetching from RCSB & file parsing (.pdb, .cif, .mmcif) via BioPython
  - Full protein & DNA chain/nucleotide/residue inspection
  - Dual-mode mutation validation:
      * Protein mutations (chain, resseq, WT AA, mutant AA, insertion code)
      * DNA substitutions (DNA chain, position, WT base, mutant base)
  - Intermolecular contact & hydrogen-bond 3D coordinate extraction
  - Comprehensive structural target retrieval across all 9 canonical categories:
      1. Delta Contacts (net, lost, gained)
      2. Delta HBonds (net, lost, gained)
      3. Delta SASA & BSA (complex, mut residue, interface BSA)
      4. Local Displacement & Internal Deformation (8Å)
      5. Cα Displacement & Local RMSD
      6. Distance Perturbations (min DNA dist, Cα-phosphate)
      7. DNA Groove Geometry (major & minor groove width)
      8. Contact Remodeling Classification
      9. Uncertainty & Calibrated Reliability (V0, G4, H5, R3, Bagged Ensemble)
  - Live H5 HistGradientBoosting inference for novel/unseen complexes
"""

import io
import os
import sys
import json
import math
import logging
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Dict, Any, List, Literal

import numpy as np
import pandas as pd

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ─── Paths ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]   # A:\project
DATA = ROOT / "data" / "structural"
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts" / "structural"

sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pdna-backend")

app = FastAPI(
    title="Protein-DNA 3D Structural Perturbation Explorer",
    version="1.1.0",
    description="Cinematic 3D molecular viewer backed by real structural-perturbation models."
)

ALLOWED_ORIGINS = [
    "https://pdna-explorer.onrender.com",
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_BYTES = 50 * 1024 * 1024   # 50 MB

# ─── Caches ──────────────────────────────────────────────────────────────────
_cache: Dict[str, Any] = {}

# ─── Dictionaries ────────────────────────────────────────────────────────────
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "UNK": "X",
}
AA1TO3 = {v: k for k, v in AA3TO1.items()}

DNA_BASE_MAP = {
    "DA": "A", "DT": "T", "DC": "C", "DG": "G", "DU": "U",
    "A": "A", "T": "T", "C": "C", "G": "G", "U": "U",
}
VALID_DNA_BASES = {"A", "T", "C", "G", "U"}

EXAMPLE_PAIRS = [
    {"pair_id": "S19_3QNO_3NCI", "WT_PDB": "3QNO", "MUT_PDB": "3NCI",
     "mutation_string": "A567Y", "protein_family": "Polymerase", "chain": "A", "resseq": 567, "orig": "A", "mut": "Y",
     "quality_tier": "GOLD", "description": "Pol β A567Y (Polymerase, GOLD, 1.88 Å)"},
    {"pair_id": "S19_2HDD_2HOS", "WT_PDB": "2HDD", "MUT_PDB": "2HOS",
     "mutation_string": "I45V", "protein_family": "Homeodomain", "chain": "A", "resseq": 45, "orig": "I", "mut": "V",
     "quality_tier": "GOLD", "description": "Homeodomain I45V (GOLD, 1.90 Å)"},
    {"pair_id": "S19_1NK0_1L5U", "WT_PDB": "1NK0", "MUT_PDB": "1L5U",
     "mutation_string": "D598A", "protein_family": "Polymerase", "chain": "A", "resseq": 598, "orig": "D", "mut": "A",
     "quality_tier": "GOLD", "description": "Pol β D598A (Polymerase, GOLD, 1.70 Å)"},
    {"pair_id": "S19_4KLD_2FMP", "WT_PDB": "4KLD", "MUT_PDB": "2FMP",
     "mutation_string": "R258A", "protein_family": "Polymerase", "chain": "A", "resseq": 258, "orig": "R", "mut": "A",
     "quality_tier": "GOLD", "description": "Pol β R258A (Polymerase, GOLD, 1.92 Å)"},
]

# ─── Pydantic schemas ────────────────────────────────────────────────────────
class MutationRequest(BaseModel):
    mutation_type: Literal["protein", "dna"] = "protein"
    chain: str
    residue_number: int
    original_code: str          # 1-letter AA or 1-letter base (A,T,C,G)
    new_code: str               # 1-letter AA or 1-letter base (A,T,C,G)
    insertion_code: str = ""

class PredictionRequest(BaseModel):
    pdb_id: Optional[str] = None
    pdb_content: Optional[str] = None
    mutation: MutationRequest

def _fetch_pdb_rcsb(pdb_id: str) -> str:
    pdb_id = pdb_id.strip().upper()
    # 1. Check local data/raw/pdb or data/pdb_cache
    candidates = [
        ROOT / "data" / "raw" / "pdb" / f"{pdb_id.lower()}.pdb",
        ROOT / "data" / "raw" / "pdb" / f"{pdb_id.upper()}.pdb",
        ROOT / "data" / "pdb_cache" / f"{pdb_id}.pdb",
        ROOT / "data" / "pdb_cache" / f"{pdb_id.lower()}.pdb",
    ]
    for p in candidates:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    return f.read()
            except Exception:
                pass

    # 2. Fetch from RCSB and cache locally
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            cache_p = ROOT / "data" / "pdb_cache" / f"{pdb_id}.pdb"
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(cache_p, "w", encoding="utf-8") as f:
                    f.write(text)
            except Exception:
                pass
            return text
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Could not fetch {pdb_id} from RCSB: {e}")

def _parse_structure(pdb_text: str, structure_id: str = "struct"):
    from Bio.PDB import PDBParser
    parser = PDBParser(QUIET=True)
    handle = io.StringIO(pdb_text)
    try:
        structure = parser.get_structure(structure_id, handle)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"PDB parse error: {e}")
    return structure

def _classify_chain(chain) -> str:
    residues = [r for r in chain.get_residues() if r.get_id()[0].strip() == ""]
    if not residues:
        return "hetero"
    dna_count = sum(1 for r in residues if r.resname.strip() in DNA_BASE_MAP)
    protein_count = sum(1 for r in residues if r.resname.strip() in AA3TO1)
    if protein_count > dna_count and protein_count > 0:
        return "protein"
    if dna_count > 0:
        return "dna"
    return "hetero"

def _structure_summary(structure) -> Dict[str, Any]:
    model = structure[0]
    chains = []
    total_atoms = 0
    for chain in model:
        chain_type = _classify_chain(chain)
        residues = []
        for res in chain.get_residues():
            hetflag, resseq, icode = res.get_id()
            if hetflag.strip() == "W":
                continue
            atoms = len(list(res.get_atoms()))
            total_atoms += atoms
            clean_resname = res.resname.strip()
            one_letter = (
                AA3TO1.get(clean_resname, "X") if chain_type == "protein"
                else DNA_BASE_MAP.get(clean_resname, clean_resname) if chain_type == "dna"
                else clean_resname
            )
            residues.append({
                "resname": clean_resname,
                "resseq": resseq,
                "icode": icode.strip(),
                "one_letter": one_letter,
                "n_atoms": atoms,
            })
        chains.append({
            "chain_id": chain.id,
            "chain_type": chain_type,
            "n_residues": len(residues),
            "residues": residues,
        })
    return {"chains": chains, "total_atoms": total_atoms, "n_models": len(list(structure.get_models()))}

# ─── Mutation validation ─────────────────────────────────────────────────────
def _validate_mutation(structure, mut: MutationRequest) -> Dict[str, Any]:
    model = structure[0]
    chain_id = mut.chain
    if chain_id not in [c.id for c in model]:
        return {"valid": False, "error": f"Chain '{chain_id}' not found in structure"}

    chain = model[chain_id]
    res_id = (" ", mut.residue_number, mut.insertion_code if mut.insertion_code else " ")
    try:
        res = chain[res_id]
    except KeyError:
        try:
            res = chain[(" ", mut.residue_number, " ")]
        except KeyError:
            available = sorted(r.get_id()[1] for r in chain.get_residues() if r.get_id()[0].strip() == "")
            return {
                "valid": False,
                "error": f"Position {mut.residue_number} not found in chain '{chain_id}'. Available: {available[:10]}..."
            }

    actual_resname = res.resname.strip()
    is_dna = actual_resname in DNA_BASE_MAP

    if mut.mutation_type == "protein":
        actual_code = AA3TO1.get(actual_resname, "X")
        if actual_code.upper() != mut.original_code.upper():
            return {
                "valid": False,
                "error": f"Residue {mut.residue_number} in chain '{chain_id}' is {actual_resname} ({actual_code}), not {mut.original_code}."
            }
        ca = list(res["CA"].get_vector()) if "CA" in res else None
        return {
            "valid": True,
            "mutation_type": "protein",
            "residue": {"resname": actual_resname, "resseq": mut.residue_number, "chain": chain_id, "one_letter": actual_code},
            "center_position": ca,
        }
    else:  # DNA substitution
        actual_code = DNA_BASE_MAP.get(actual_resname, actual_resname)
        if actual_code.upper() != mut.original_code.upper():
            return {
                "valid": False,
                "error": f"Nucleotide at position {mut.residue_number} in chain '{chain_id}' is {actual_resname} ({actual_code}), not {mut.original_code}."
            }
        # Find representative center atom (C1*, C1', P, or first atom)
        center_atom = None
        for aname in ["C1*", "C1'", "P", "C4'", "N1", "N9"]:
            if aname in res:
                center_atom = list(res[aname].get_vector())
                break
        if not center_atom and len(list(res.get_atoms())) > 0:
            center_atom = list(next(res.get_atoms()).get_vector())

        return {
            "valid": True,
            "mutation_type": "dna",
            "nucleotide": {"resname": actual_resname, "resseq": mut.residue_number, "chain": chain_id, "one_letter": actual_code},
            "center_position": center_atom,
        }

# ─── Intermolecular contacts & H-bonds computation ──────────────────────────
def _compute_intermolecular_interactions(structure, max_contact_dist=4.0, max_hbond_dist=3.5) -> Dict[str, Any]:
    """Compute all protein-DNA interface contacts and H-bond donor-acceptor pairs."""
    from Bio.PDB import NeighborSearch
    model = structure[0]
    prot_atoms = []
    dna_atoms = []

    for chain in model:
        ctype = _classify_chain(chain)
        for res in chain:
            if res.id[0].strip() == "":
                if ctype == "dna" or res.resname.strip() in DNA_BASE_MAP:
                    dna_atoms.extend(list(res.get_atoms()))
                elif ctype == "protein" or res.resname.strip() in AA3TO1:
                    prot_atoms.extend(list(res.get_atoms()))

    if not prot_atoms or not dna_atoms:
        return {"contacts": [], "hbonds": [], "n_contacts": 0, "n_hbonds": 0}

    ns = NeighborSearch(dna_atoms)
    contacts = []
    hbonds = []

    # Donor/acceptor heavy elements
    hbond_elements = {"N", "O"}

    for pa in prot_atoms:
        pcoord = pa.get_coord()
        nearby = ns.search(pcoord, max_contact_dist, "A")
        for da in nearby:
            dist = float(np.linalg.norm(pcoord - da.get_coord()))
            pres = pa.get_parent()
            dres = da.get_parent()
            entry = {
                "prot_chain": pres.get_parent().id,
                "prot_res": pres.id[1],
                "prot_resname": pres.resname.strip(),
                "prot_atom": pa.name,
                "prot_coord": [float(c) for c in pcoord],
                "dna_chain": dres.get_parent().id,
                "dna_res": dres.id[1],
                "dna_resname": dres.resname.strip(),
                "dna_atom": da.name,
                "dna_coord": [float(c) for c in da.get_coord()],
                "dist": round(dist, 2),
            }
            contacts.append(entry)

            # Hydrogen bond check
            if pa.element in hbond_elements and da.element in hbond_elements and dist <= max_hbond_dist and dist >= 2.3:
                hbonds.append(entry)

    return {
        "contacts": contacts,
        "hbonds": hbonds,
        "n_contacts": len(contacts),
        "n_hbonds": len(hbonds),
    }

# ─── Chemical deltas ─────────────────────────────────────────────────────────
MUTATION_DELTAS = {
    "MW":       {"A":89,"R":174,"N":132,"D":133,"C":121,"Q":146,"E":147,"G":75,"H":155,"I":131,
                 "L":131,"K":146,"M":149,"F":165,"P":115,"S":105,"T":119,"W":204,"Y":181,"V":117},
    "VOL":      {"A":88,"R":173,"N":111,"D":111,"C":108,"Q":143,"E":138,"G":60,"H":153,"I":166,
                 "L":166,"K":168,"M":162,"F":189,"P":129,"S":89,"T":116,"W":228,"Y":193,"V":140},
    "CHARGE":   {"A":0,"R":1,"N":0,"D":-1,"C":0,"Q":0,"E":-1,"G":0,"H":0.1,"I":0,
                 "L":0,"K":1,"M":0,"F":0,"P":0,"S":0,"T":0,"W":0,"Y":0,"V":0},
    "HYDRO":    {"A":1.8,"R":-4.5,"N":-3.5,"D":-3.5,"C":2.5,"Q":-3.5,"E":-3.5,"G":-0.4,"H":-3.2,"I":4.5,
                 "L":3.8,"K":-3.9,"M":1.9,"F":2.8,"P":-1.6,"S":-0.8,"T":-0.7,"W":-0.9,"Y":-1.3,"V":4.2},
    "POLARITY": {"A":0,"R":1,"N":1,"D":1,"C":0,"Q":1,"E":1,"G":0,"H":1,"I":0,
                 "L":0,"K":1,"M":0,"F":0,"P":0,"S":1,"T":1,"W":0,"Y":1,"V":0},
    "AROMATIC": {"A":0,"R":0,"N":0,"D":0,"C":0,"Q":0,"E":0,"G":0,"H":1,"I":0,
                 "L":0,"K":0,"M":0,"F":1,"P":0,"S":0,"T":0,"W":1,"Y":1,"V":0},
    "H_DONORS": {"A":1,"R":5,"N":2,"D":1,"C":1,"Q":2,"E":1,"G":1,"H":2,"I":1,
                 "L":1,"K":3,"M":1,"F":1,"P":1,"S":2,"T":2,"W":2,"Y":2,"V":1},
    "H_ACCEPT": {"A":1,"R":1,"N":2,"D":2,"C":1,"Q":2,"E":2,"G":1,"H":1,"I":1,
                 "L":1,"K":1,"M":1,"F":0,"P":1,"S":2,"T":2,"W":1,"Y":2,"V":1},
    "FLEX":     {"A":0.36,"R":0.53,"N":0.46,"D":0.51,"C":0.35,"Q":0.49,"E":0.50,"G":0.54,"H":0.32,"I":0.37,
                 "L":0.37,"K":0.47,"M":0.32,"F":0.31,"P":0.51,"S":0.51,"T":0.44,"W":0.31,"Y":0.42,"V":0.39},
}

DNA_BASE_PROPERTIES = {
    "A": {"type": "Purine", "mw": 331.2, "h_donors": 1, "h_acceptors": 3, "base_pair": "T"},
    "T": {"type": "Pyrimidine", "mw": 322.2, "h_donors": 1, "h_acceptors": 2, "base_pair": "A"},
    "G": {"type": "Purine", "mw": 347.2, "h_donors": 2, "h_acceptors": 3, "base_pair": "C"},
    "C": {"type": "Pyrimidine", "mw": 307.2, "h_donors": 1, "h_acceptors": 2, "base_pair": "G"},
    "U": {"type": "Pyrimidine", "mw": 308.2, "h_donors": 1, "h_acceptors": 2, "base_pair": "A"},
}

def _compute_mutation_deltas(orig: str, new: str) -> Dict[str, float]:
    deltas = {}
    for prop, table in MUTATION_DELTAS.items():
        o = table.get(orig.upper(), 0)
        n = table.get(new.upper(), 0)
        deltas[f"delta_{prop.lower()}"] = float(n - o)
    return deltas

def _extract_interface_context(structure, chain_id: str, resseq: int, radius: float = 8.0) -> Dict[str, Any]:
    from Bio.PDB import NeighborSearch
    model = structure[0]
    atoms = list(model.get_atoms())
    ns = NeighborSearch(atoms)

    try:
        chain = model[chain_id]
        res = chain[(" ", resseq, " ")]
    except KeyError:
        return {}

    center = None
    for atom_key in ["CA", "C1*", "C1'", "P"]:
        if atom_key in res:
            center = res[atom_key].get_vector()
            break
    if center is None and len(list(res.get_atoms())) > 0:
        center = next(res.get_atoms()).get_vector()
    if center is None:
        return {}

    center_array = np.array([center[0], center[1], center[2]])
    nearby = ns.search(center_array, radius, "A")

    n_protein_atoms = 0
    n_dna_atoms = 0
    min_dna_dist = 999.0

    for atom in nearby:
        r = atom.get_parent()
        rname = r.resname.strip()
        if rname in DNA_BASE_MAP:
            n_dna_atoms += 1
            d = np.linalg.norm(np.array(list(atom.get_vector())) - center_array)
            if d < min_dna_dist:
                min_dna_dist = d
        elif rname in AA3TO1:
            n_protein_atoms += 1

    packing_density = len(nearby) / (4/3 * math.pi * radius**3)
    at_interface = min_dna_dist < radius

    return {
        "n_nearby_atoms": len(nearby),
        "n_protein_atoms": n_protein_atoms,
        "n_dna_atoms": n_dna_atoms,
        "min_dna_dist": float(min_dna_dist) if min_dna_dist < 999 else float(radius),
        "packing_density_8A": float(packing_density),
        "at_interface": bool(at_interface),
    }

# ─── Dataset & Model Cache Helpers ───────────────────────────────────────────
def _get_expanded_dataset() -> Optional[pd.DataFrame]:
    if "dataset" not in _cache:
        p = DATA / "stage19_expanded_safe_pairs.parquet"
        _cache["dataset"] = pd.read_parquet(p) if p.exists() else None
    return _cache["dataset"]

def _get_stage14_dataset() -> Optional[pd.DataFrame]:
    if "stage14" not in _cache:
        p = DATA / "stage14_structural_targets.parquet"
        if not p.exists():
            p = DATA / "stage14_all_validated_pairs.parquet"
        _cache["stage14"] = pd.read_parquet(p) if p.exists() else None
    return _cache["stage14"]

def _get_v3_repaired_dataset() -> Optional[pd.DataFrame]:
    """Phase 3 Canonical Repaired Ground-Truth Dataset (N=303 Safe Pairs)."""
    if "v3_dataset" not in _cache:
        p = DATA / "canonical_repaired_structural_targets_v3.parquet"
        if p.exists():
            df3 = pd.read_parquet(p)
            df14 = _get_stage14_dataset()
            df19 = _get_expanded_dataset()
            
            mut_map = {}
            if df14 is not None and "mutation_string" in df14.columns:
                for _, r in df14.iterrows():
                    if pd.notnull(r.get("mutation_string")) and str(r["mutation_string"]).strip():
                        mut_map[r["pair_id"]] = str(r["mutation_string"]).strip()
            if df19 is not None and "mutation_string" in df19.columns:
                for _, r in df19.iterrows():
                    if pd.notnull(r.get("mutation_string")) and str(r["mutation_string"]).strip():
                        mut_map[r["pair_id"]] = str(r["mutation_string"]).strip()

            clean_muts = []
            for _, r in df3.iterrows():
                pid = r["pair_id"]
                ms = mut_map.get(pid, "")
                if not ms:
                    parts = pid.split("_")
                    if len(parts) >= 6:
                        ms = f"{parts[3]}{parts[2]}{parts[4]}"
                clean_muts.append(ms)
            df3["mutation_string"] = clean_muts
            _cache["v3_dataset"] = df3
        else:
            _cache["v3_dataset"] = _get_expanded_dataset()
    return _cache["v3_dataset"]

def _get_phase3_oof_predictions() -> Optional[pd.DataFrame]:
    """Phase 3 Canonical Out-of-Fold Predictions (5-Fold WT & 8-Fold Family)."""
    if "phase3_oof" not in _cache:
        p = RESULTS / "structural" / "canonical_oof_predictions_phase3.parquet"
        _cache["phase3_oof"] = pd.read_parquet(p) if p.exists() else None
    return _cache["phase3_oof"]

def _get_stage22_specialists() -> Optional[pd.DataFrame]:
    if "stage22" not in _cache:
        p = ROOT / "results" / "best_models" / "stage22_specialist_oof_predictions.parquet"
        if not p.exists():
            p = DATA / "stage22_specialist_oof_predictions.parquet"
        _cache["stage22"] = pd.read_parquet(p) if p.exists() else None
    return _cache["stage22"]

def _get_h5_models():
    if "h5_models" not in _cache:
        p = ROOT / "results" / "best_models" / "stage19_trained_h5_models.pkl"
        if not p.exists():
            p = DATA / "stage19_trained_h5_models.pkl"
        if p.exists():
            import pickle
            with open(p, "rb") as f:
                _cache["h5_models"] = pickle.load(f)
        else:
            _cache["h5_models"] = None
    return _cache["h5_models"]

# ─── Comprehensive Lookup & Prediction Engine ────────────────────────────────
def _lookup_complete_profile(wt_pdb: str, mut_string: str) -> Optional[Dict[str, Any]]:
    """Query canonical datasets for Phase 3 models and repaired ground truth."""
    df_v3 = _get_v3_repaired_dataset()
    df_p3 = _get_phase3_oof_predictions()
    df22 = _get_stage22_specialists()

    if df_v3 is None:
        return None

    mask = (df_v3["WT_PDB"].str.upper() == wt_pdb.upper()) & \
           (df_v3["mutation_string"].str.upper() == mut_string.upper())
    hits = df_v3[mask]
    if hits.empty:
        # Secondary fallback: match on mutation position and amino acid codes if parsed
        return None

    tier_order = {"GOLD": 0, "SILVER": 1, "BRONZE": 2}
    hits_sorted = hits.copy()
    hits_sorted["_rank"] = hits_sorted["quality_tier"].map(lambda t: tier_order.get(str(t).upper(), 3))
    hits_sorted = hits_sorted.sort_values("_rank")

    row_v3 = hits_sorted.iloc[0]
    pair_id = row_v3["pair_id"]

    # Match Phase 3 OOF predictions
    row_p3 = None
    if df_p3 is not None and "pair_id" in df_p3.columns:
        m_p3 = df_p3["pair_id"] == pair_id
        if m_p3.any():
            row_p3 = df_p3[m_p3].iloc[0]

    # Match stage 22 specialist OOF predictions
    row22 = None
    if df22 is not None and "pair_id" in df22.columns:
        m22 = df22["pair_id"] == pair_id
        if m22.any():
            row22 = df22[m22].iloc[0]

    def _val(val):
        return None if (val is None or (isinstance(val, float) and math.isnan(val))) else float(val)

    # ── Repaired Canonical Ground-Truth Targets (Exact Physics) ──
    targets = {
        "delta_contacts": _val(row_v3.get("TARGET_delta_contacts_repaired")),
        "contacts_lost": _val(row_v3.get("TARGET_contacts_lost_repaired")),
        "contacts_gained": _val(row_v3.get("TARGET_contacts_gained_repaired")),
        "delta_hbonds": _val(row_v3.get("TARGET_delta_hbonds_repaired")),
        "hbonds_lost": _val(row_v3.get("TARGET_hbonds_lost_repaired")),
        "hbonds_gained": _val(row_v3.get("TARGET_hbonds_gained_repaired")),
        "delta_bsa": _val(row_v3.get("TARGET_delta_bsa_repaired")),
        "delta_sasa_complex": _val(row_v3.get("TARGET_delta_sasa_complex")),
        "delta_mut_res_sasa": _val(row_v3.get("TARGET_delta_mut_res_sasa_repaired")),
        "internal_deformation_8A": _val(row_v3.get("TARGET_internal_deformation_8A")),
        "ca_displacement": _val(row_v3.get("TARGET_ca_displacement")),
        "local_rmsd": _val(row_v3.get("TARGET_interface_rmsd_repaired")),  # Corrected physical interface RMSD
        "interface_rmsd": _val(row_v3.get("TARGET_interface_rmsd_repaired")),
        "global_bb_rmsd": _val(row_v3.get("TARGET_global_bb_rmsd_verified") or row_v3.get("TARGET_global_bb_rmsd")),
        "delta_min_dna_dist": _val(row_v3.get("TARGET_delta_min_dna_dist")),
        "delta_ca_phosphate_dist": _val(row_v3.get("TARGET_delta_ca_phosphate_dist")),
        "delta_major_groove_width": _val(row_v3.get("TARGET_delta_major_groove_width")),
        "delta_minor_groove_width": _val(row_v3.get("TARGET_delta_minor_groove_width")),
        "has_contact_loss": bool(row_v3.get("TARGET_has_contact_loss_repaired")) if row_v3.get("TARGET_has_contact_loss_repaired") is not None else None,
        "has_contact_gain": bool(row_v3.get("TARGET_has_contact_gain_repaired")) if row_v3.get("TARGET_has_contact_gain_repaired") is not None else None,
    }

    # ── Phase 3 Out-of-Sample Predictions & Calibrated Uncertainty ──
    phase3_preds = {}
    if row_p3 is not None:
        router_pred = None
        router_sigma = None
        if row22 is not None:
            v0 = _val(row22.get("oof_wt_v0"))
            g4 = _val(row22.get("oof_wt_g4"))
            h5 = _val(row22.get("oof_wt_h5"))
            if v0 is not None and g4 is not None and h5 is not None:
                router_pred = round(0.25 * v0 + 0.55 * g4 + 0.20 * h5, 4)
            router_sigma = _val(row22.get("sigma_wt_r3") or row22.get("sigma_wt_g4") or 0.1475)
        if router_pred is None:
            router_pred = _val(row_p3.get("WT_Complex_HeldOut_internal_deformation_8A_m1_pred"))
            router_sigma = _val(row_p3.get("WT_Complex_HeldOut_internal_deformation_8A_m1_unc"))

        phase3_preds = {
            "delta_contacts": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_delta_contacts_p3_derived_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_delta_contacts_m1_unc")),
                "model": "M7_Phase3_DerivedNetChange (Conservation-enforced Hurdle + Median GBDT)",
                "unit": "contacts",
            },
            "contacts_lost": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_contacts_lost_p3_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_contacts_lost_m1_unc")),
                "model": "M7_Phase3_Specialist (Poisson Hurdle + Geometry Ridge)",
                "unit": "contacts",
            },
            "contacts_gained": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_contacts_gained_p3_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_contacts_gained_m1_unc")),
                "model": "M7_Phase3_Specialist (Poisson Hurdle + Geometry Ridge)",
                "unit": "contacts",
            },
            "delta_hbonds": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_delta_hbonds_p3_blend_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_delta_hbonds_m1_unc")),
                "model": "M6_Phase2_BlendedHybrid (Direct GBDT + Derived Net)",
                "unit": "H-bonds",
            },
            "hbonds_lost": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_hbonds_lost_p3_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_hbonds_lost_m1_unc")),
                "model": "M7_Phase3_Specialist (Hurdle + Ridge)",
                "unit": "H-bonds",
            },
            "hbonds_gained": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_hbonds_gained_p3_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_hbonds_gained_m1_unc")),
                "model": "M7_Phase3_Specialist (Hurdle + In-Fold Ridge)",
                "unit": "H-bonds",
            },
            "delta_bsa": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_delta_bsa_p3_hybrid_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_delta_bsa_m1_unc")),
                "model": "M7_Phase3_HybridEnsemble (Physical Contact Coupling + Regularized Tree)",
                "unit": "Å²",
            },
            "delta_mut_res_sasa": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_delta_mut_res_sasa_m1_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_delta_mut_res_sasa_m1_unc")),
                "model": "M1_OptimizedGBDT",
                "unit": "Å²",
            },
            "interface_rmsd": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_interface_rmsd_p3_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_interface_rmsd_m1_unc")),
                "model": "M7_Phase3_TreeEnsemble (Poisson GBDT + Random Forest Blend)",
                "unit": "Å",
            },
            "global_bb_rmsd": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_global_bb_rmsd_m1_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_global_bb_rmsd_m1_unc")),
                "model": "M3_HuberRegressor",
                "unit": "Å",
            },
            "ca_displacement": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_ca_displacement_aligned_m1_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_ca_displacement_aligned_m1_unc")),
                "model": "M5_Poisson",
                "unit": "Å",
            },
            "internal_deformation_8A": {
                "value": router_pred,
                "uncertainty": router_sigma,
                "model": "Model_R3_RegimeRouter (Multi-Scale Geometric ViT Router)",
                "unit": "Å",
            },
            "delta_ca_phosphate_dist": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_delta_ca_phosphate_dist_m1_pred")),
                "uncertainty": _val(row_p3.get("WT_Complex_HeldOut_delta_ca_phosphate_dist_m1_unc")),
                "model": "M2_TunedGBDT_Shallow",
                "unit": "Å",
            },
            "delta_major_groove_width": {
                "value": 0.0,
                "uncertainty": 0.294,
                "model": "B0_ZeroChange (Optimal Zero Baseline)",
                "unit": "Å",
            },
            "delta_minor_groove_width": {
                "value": 0.0,
                "uncertainty": 0.350,
                "model": "B0_ZeroChange (Optimal Zero Baseline)",
                "unit": "Å",
            },
            "prob_contact_loss": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_has_contact_loss_m1_pred")),
                "model": "M1_OptimizedGBDT (Edge Loss Classifier, AUROC 0.9196)",
                "unit": "prob",
            },
            "prob_contact_gain": {
                "value": _val(row_p3.get("WT_Complex_HeldOut_has_contact_gain_m1_pred")),
                "model": "M1_OptimizedGBDT (Edge Gain Classifier, AUROC 0.8907)",
                "unit": "prob",
            },
        }

    # Specialist Model predictions & uncertainties
    specialists = {}
    if row22 is not None:
        specialists = {
            "Model_V0_StructureViT": {
                "pred_internal_deform": _val(row22.get("oof_wt_v0")),
                "sigma_calibrated": _val(row22.get("sigma_wt_v0")),
                "architecture": "Structure-ViT Small-A (P2 radial encoding)",
            },
            "Model_G4_GeometryViT": {
                "pred_internal_deform": _val(row22.get("oof_wt_g4")),
                "sigma_calibrated": _val(row22.get("sigma_wt_g4")),
                "architecture": "Geometry-ViT Small-A (5 distance bins + structural roles)",
            },
            "Model_R3_RegimeRouter": {
                "pred_internal_deform": _val(phase3_preds.get("internal_deformation_8A", {}).get("value")),
                "sigma_calibrated": _val(phase3_preds.get("internal_deformation_8A", {}).get("uncertainty")),
                "architecture": "Regime Router (0.25 V0 + 0.55 G4 + 0.20 H5)",
            },
            "Model_H5_Tabular": {
                "pred_internal_deform": _val(row22.get("oof_wt_h5")),
                "sigma_calibrated": _val(row22.get("sigma_wt_h5")),
                "architecture": "HistGradientBoosting (76 multiscale features)",
            },
        }

    return {
        "pair_id": pair_id,
        "quality_tier": str(row_v3.get("quality_tier", "GOLD")),
        "protein_family": str(row_v3.get("protein_family", "Unknown")),
        "targets": targets,
        "phase3_predictions": phase3_preds,
        "specialist_predictions": specialists,
    }

def _run_h5_live_prediction(orig_aa: str, new_aa: str, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    h5_data = _get_h5_models()
    if h5_data is None:
        return None
    try:
        feature_cols = h5_data.get("feature_columns", [])
        l1 = h5_data.get("L1_retrained_h5", {})
        geom_model = l1.get("geom")
        if geom_model is None:
            return None

        deltas = _compute_mutation_deltas(orig_aa, new_aa)
        feat = {}
        for col in feature_cols:
            col_l = col.lower()
            matched = False
            for k, v in deltas.items():
                if k in col_l or col_l.endswith(k.split("_")[-1]):
                    feat[col] = v
                    matched = True
                    break
            if not matched:
                if "min_dna_dist" in col_l:
                    feat[col] = ctx.get("min_dna_dist", 5.0)
                elif "packing_density" in col_l:
                    feat[col] = ctx.get("packing_density_8A", 0.01)
                elif "n_nearby" in col_l or "density" in col_l:
                    feat[col] = ctx.get("n_nearby_atoms", 20)
                else:
                    feat[col] = 0.0

        X = pd.DataFrame([feat])[feature_cols]
        pred_deform = float(geom_model.predict(X)[0])

        clf_rem = l1.get("clf_rem")
        has_remodeling_prob = None
        if clf_rem is not None:
            try:
                p = clf_rem.predict_proba(X)[0]
                has_remodeling_prob = float(p[1]) if len(p) > 1 else float(p[0])
            except Exception:
                pass

        reg_dc = l1.get("reg_dc")
        pred_delta_contacts = None
        if reg_dc is not None:
            try:
                pred_delta_contacts = float(reg_dc.predict(X)[0])
            except Exception:
                pass

        return {
            "model": "H5_HistGradientBoosting (L1)",
            "internal_deformation_8A": round(pred_deform, 4),
            "sigma_calibrated": 0.421,  # from canonical uncertainty table (MAE=0.8016)
            "has_remodeling_prob": round(has_remodeling_prob, 3) if has_remodeling_prob else None,
            "delta_contacts": round(pred_delta_contacts, 2) if pred_delta_contacts else None,
        }
    except Exception as e:
        log.warning(f"H5 live prediction failed: {e}")
        return None

# ─── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "project_root": str(ROOT)}

@app.get("/api/examples")
def get_examples():
    return {"examples": EXAMPLE_PAIRS}

@app.get("/api/benchmark/summary")
def benchmark_summary():
    candidates = [
        RESULTS / "structural" / "canonical_phase3_model_comparison_table.csv",
        ROOT / "final" / "tables" / "canonical_model_comparison_table.csv",
        RESULTS / "structural" / "canonical_model_comparison_table.csv",
    ]
    csv_path = None
    for c in candidates:
        if c.exists():
            csv_path = c
            break
    if not csv_path:
        raise HTTPException(status_code=404, detail="Canonical benchmark not found")
    df = pd.read_csv(csv_path)
    df_wt = df[df["Regime"] == "WT_Complex_HeldOut"]
    df_clean = df_wt.replace({np.nan: None})
    records = []
    for r in df_clean.to_dict(orient="records"):
        cleaned = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()}
        records.append(cleaned)
    return {"rows": records, "n_rows": len(records)}

@app.get("/api/structure/fetch/{pdb_id}")
def fetch_structure(pdb_id: str):
    pdb_id = pdb_id.strip().upper()
    if not (3 <= len(pdb_id) <= 6 and pdb_id.isalnum()):
        raise HTTPException(status_code=400, detail="Invalid PDB ID format")
    pdb_text = _fetch_pdb_rcsb(pdb_id)
    structure = _parse_structure(pdb_text, pdb_id)
    summary = _structure_summary(structure)
    return {"pdb_id": pdb_id, "pdb_text": pdb_text, "summary": summary}

@app.post("/api/structure/upload")
async def upload_structure(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds max size ({MAX_FILE_BYTES // 1024 // 1024} MB)")

    filename = file.filename or "upload.pdb"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdb", ".ent", ".cif", ".mmcif"}:
        raise HTTPException(status_code=422, detail=f"Unsupported format '{suffix}'. Use .pdb or .cif")

    pdb_text = content.decode("utf-8", errors="replace")

    if suffix in {".cif", ".mmcif"}:
        try:
            from Bio.PDB import MMCIFParser
            parser = MMCIFParser(QUIET=True)
            with tempfile.NamedTemporaryFile(suffix=".cif", delete=False, mode="w") as tf:
                tf.write(pdb_text)
                tf_name = tf.name
            structure = parser.get_structure("upload", tf_name)
            os.unlink(tf_name)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"mmCIF parse error: {e}")
    else:
        structure = _parse_structure(pdb_text, "upload")

    summary = _structure_summary(structure)
    return {"filename": filename, "pdb_text": pdb_text, "summary": summary}

@app.post("/api/structure/interactions")
def compute_interactions(
    pdb_id: Optional[str] = Query(None),
    pdb_text: Optional[str] = Query(None),
    max_contact_dist: float = Query(4.0),
    max_hbond_dist: float = Query(3.5),
):
    """Compute all 3D intermolecular contacts and H-bonds for structure overlay."""
    if pdb_text:
        structure = _parse_structure(pdb_text, "temp")
    elif pdb_id:
        raw = _fetch_pdb_rcsb(pdb_id)
        structure = _parse_structure(raw, pdb_id)
    else:
        raise HTTPException(status_code=400, detail="Provide pdb_id or pdb_text")

    interactions = _compute_intermolecular_interactions(structure, max_contact_dist, max_hbond_dist)
    return interactions

@app.post("/api/mutation/validate")
def validate_mutation(
    pdb_id: Optional[str] = Query(None),
    pdb_text: Optional[str] = Query(None),
    mutation_type: Literal["protein", "dna"] = Query("protein"),
    chain: str = Query(...),
    resseq: int = Query(...),
    orig_code: str = Query(...),
    new_code: str = Query(...),
    icode: str = Query(""),
):
    if pdb_text:
        structure = _parse_structure(pdb_text, "temp")
    elif pdb_id:
        raw = _fetch_pdb_rcsb(pdb_id)
        structure = _parse_structure(raw, pdb_id)
    else:
        raise HTTPException(status_code=400, detail="Provide pdb_id or pdb_text")

    mut = MutationRequest(
        mutation_type=mutation_type,
        chain=chain,
        residue_number=resseq,
        original_code=orig_code,
        new_code=new_code,
        insertion_code=icode,
    )
    result = _validate_mutation(structure, mut)
    return result

@app.post("/api/predict")
def predict_perturbation(req: PredictionRequest):
    """Run structural-perturbation prediction and retrieve empirical metrics."""
    if req.pdb_content:
        pdb_text = req.pdb_content
        pdb_id = req.pdb_id or "custom"
    elif req.pdb_id:
        pdb_id = req.pdb_id.strip().upper()
        pdb_text = _fetch_pdb_rcsb(pdb_id)
    else:
        raise HTTPException(status_code=400, detail="Provide pdb_id or pdb_content")

    structure = _parse_structure(pdb_text, pdb_id)
    mut = req.mutation

    # Validate
    val = _validate_mutation(structure, mut)
    if not val["valid"]:
        raise HTTPException(status_code=422, detail=val["error"])

    # Extract interface context
    ctx = _extract_interface_context(structure, mut.chain, mut.residue_number)

    # Mutation descriptor
    mutation_string = f"{mut.original_code}{mut.residue_number}{mut.new_code}"

    # Query empirical datasets
    empirical_profile = _lookup_complete_profile(pdb_id, mutation_string) if mut.mutation_type == "protein" else None

    # Run live model inference if protein mutation
    h5_pred = None
    chemistry = None
    dna_properties = None

    if mut.mutation_type == "protein":
        h5_pred = _run_h5_live_prediction(mut.original_code, mut.new_code, ctx)
        chemistry = _compute_mutation_deltas(mut.original_code, mut.new_code)
    else:
        dna_properties = {
            "wt_base": DNA_BASE_PROPERTIES.get(mut.original_code.upper(), {}),
            "mut_base": DNA_BASE_PROPERTIES.get(mut.new_code.upper(), {}),
            "note": "In the canonical benchmark, DNA groove geometry changes remained within crystallographic noise (Zero-change baseline unbeatable). Interface contacts and distance perturbations are computed from the real WT complex coordinates."
        }

    warnings = []
    if mut.mutation_type == "dna":
        warnings.append("DNA substitution: Backbone geometry changes are within experimental crystallographic noise. Showing WT contact context.")
    elif empirical_profile is None and h5_pred is None:
        warnings.append("No trained model artifacts available for novel complex. Showing geometric interface context.")

    phase3_preds = empirical_profile.get("phase3_predictions") if empirical_profile else {}
    specialist_preds = empirical_profile.get("specialist_predictions") if empirical_profile else {}

    return {
        "pdb_id": pdb_id,
        "mutation": {
            "mutation_type": mut.mutation_type,
            "chain": mut.chain,
            "residue_number": mut.residue_number,
            "original_code": mut.original_code,
            "new_code": mut.new_code,
            "mutation_string": mutation_string,
        },
        "interface_context": ctx,
        "empirical_data": empirical_profile,
        "phase3_predictions": phase3_preds,
        "model_predictions": {"H5_tabular": h5_pred} if h5_pred else {},
        "specialist_predictions": specialist_preds,
        "mutation_chemistry": chemistry,
        "dna_properties": dna_properties,
        "center_position": val.get("center_position"),
        "warnings": warnings,
    }

@app.get("/api/models/status")
def model_status():
    v3_targets = DATA / "canonical_repaired_structural_targets_v3.parquet"
    p3_oof = RESULTS / "structural" / "canonical_oof_predictions_phase3.parquet"
    p3_table = RESULTS / "structural" / "canonical_phase3_model_comparison_table.csv"
    h5_path = DATA / "stage19_trained_h5_models.pkl"
    vit_tok = DATA / "stage20_structural_tokens.pkl"
    geom_tok = DATA / "stage21_geometric_tokens.pkl"
    ds_path = DATA / "stage19_expanded_safe_pairs.parquet"
    d14_path = DATA / "stage14_structural_targets.parquet"
    d22_path = ROOT / "results" / "best_models" / "stage22_specialist_oof_predictions.parquet"
    if not d22_path.exists():
        d22_path = DATA / "stage22_specialist_oof_predictions.parquet"

    return {
        "artifacts": {
            "Phase3_Canonical_Repaired_Targets": {
                "available": v3_targets.exists(),
                "n_pairs": 303,
                "path": str(v3_targets),
                "description": "Repaired physical ground truth with exact conservation (v3)"
            },
            "Phase3_Canonical_OOF_Predictions": {
                "available": p3_oof.exists(),
                "path": str(p3_oof),
                "description": "Out-of-sample Phase 3 predictions across 5-fold WT and 8-fold Family CV"
            },
            "Phase3_Benchmark_Summary": {
                "available": p3_table.exists(),
                "path": str(p3_table),
                "description": "Authoritative canonical Phase 3 benchmark metrics"
            },
            "Model_R3_RegimeRouter": {
                "available": d22_path.exists(),
                "path": str(d22_path),
                "description": "Multi-Scale Geometric ViT Router (R2=0.5498)"
            },
            "H5_HistGradientBoosting": {
                "available": h5_path.exists(),
                "path": str(h5_path),
                "description": "L1 retrained ensemble (76 features)"
            },
            "Model_V0_StructureViT": {
                "available": vit_tok.exists(),
                "path": str(vit_tok),
                "description": "ViT Small-A with P2 radial encoding"
            },
            "Model_G4_GeometryViT": {
                "available": geom_tok.exists(),
                "path": str(geom_tok),
                "description": "Geometry-ViT Small-A with 5 distance bins"
            },
            "Dataset_N303_Experimental": {
                "available": ds_path.exists(),
                "n_pairs": 303,
                "path": str(ds_path)
            },
            "Dataset_SASA_Groove_D14": {
                "available": d14_path.exists(),
                "n_pairs": 358,
                "path": str(d14_path)
            },
        }
    }

# ─── Static files mounting (serves production build of frontend) ─────────────
from fastapi.staticfiles import StaticFiles

FRONTEND_DIST = ROOT / "front-end" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
