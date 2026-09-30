"""
Stage 29: Multi-Scale Patch Extractor
======================================
Extracts nested interaction patches centered around a mutation site
at multiple concentric radii:
    P2  (2 Å)
    P4  (4 Å)
    P6  (6 Å)
    P8  (8 Å)
    P10 (10 Å)

Parses full atomic 3D structures from PDB files when available,
and provides robust fallback extraction from structural metadata.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    from Bio.PDB import PDBParser
    HAS_BIOPDB = True
except ImportError:
    HAS_BIOPDB = False

from .canonical_frame import CanonicalFrame, compute_canonical_frame

RADII = [2.0, 4.0, 6.0, 8.0, 10.0]
DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'RA', 'RC', 'RG', 'RU', 'U'}
BASE_ATOMS = {'N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', 'O2', 'O4', 'O6', 'C2', 'C4', 'C5', 'C6', 'C7', 'C8'}


@dataclass
class AtomRecord:
    name: str
    element: str
    coord: np.ndarray  # (3,) global
    local_coord: np.ndarray  # (3,) canonical
    is_dna: bool
    is_mutated: bool
    chain_id: str
    resseq: int
    resname: str
    charge: float = 0.0
    vdw: float = 1.70


@dataclass
class InteractionPatch:
    mutation_key: str
    pdb_id: str
    chain_id: str
    pos: int
    wt_entity: str
    mut_entity: str
    is_dna_mutation: bool
    radius: float
    origin: np.ndarray
    frame: CanonicalFrame
    atoms: List[AtomRecord] = field(default_factory=list)
    protein_atoms: List[AtomRecord] = field(default_factory=list)
    dna_atoms: List[AtomRecord] = field(default_factory=list)
    mutated_atoms: List[AtomRecord] = field(default_factory=list)
    protein_residues: List[Tuple[str, int, str]] = field(default_factory=list)  # (chain, resseq, resname)
    dna_nucleotides: List[Tuple[str, int, str]] = field(default_factory=list)
    n_prot_atoms: int = 0
    n_dna_atoms: int = 0
    n_prot_dna_contacts_5A: int = 0
    min_prot_dna_dist: float = 99.0
    interface_density: float = 0.0


_PDB_CACHE = {}


def _get_pdb_atoms(pdb_path: str) -> List[Dict]:
    """
    Parses all heavy atoms from a PDB file once and caches them in memory.
    """
    if pdb_path in _PDB_CACHE:
        return _PDB_CACHE[pdb_path]

    if not HAS_BIOPDB or not os.path.exists(pdb_path):
        _PDB_CACHE[pdb_path] = []
        return []

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure('patch', pdb_path)
    except Exception:
        _PDB_CACHE[pdb_path] = []
        return []

    model = next(iter(structure), None)
    if model is None:
        _PDB_CACHE[pdb_path] = []
        return []

    all_atoms = []
    for chain in model:
        c_id = chain.id
        for res in chain:
            r_seq = res.id[1]
            r_name = res.get_resname().strip().upper()
            is_dna = (r_name in DNA_RESNAMES) or (r_name.startswith('D') and len(r_name) <= 3)

            for atom in res.get_atoms():
                if atom.element == 'H':
                    continue
                coord = np.asarray(atom.get_coord(), dtype=np.float64)
                elem = atom.element.strip().upper() if atom.element else atom.get_name()[0].upper()
                aname = atom.get_name().strip().upper()

                rec = {
                    'name': aname,
                    'element': elem,
                    'coord': coord,
                    'is_dna': is_dna,
                    'chain_id': c_id,
                    'resseq': r_seq,
                    'resname': r_name,
                }
                all_atoms.append(rec)

    _PDB_CACHE[pdb_path] = all_atoms
    return all_atoms


def parse_pdb_full(
    pdb_path: str,
    target_chain: str,
    target_pos: int,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Parses or filters atoms from cached PDB into (mutated_atoms, protein_atoms, dna_atoms).
    """
    all_atoms = _get_pdb_atoms(pdb_path)
    if not all_atoms:
        return [], [], []

    target_atoms = []
    prot_atoms = []
    dna_atoms = []

    for a in all_atoms:
        is_target = (a['chain_id'] == target_chain and a['resseq'] == target_pos)
        rec = dict(a)
        rec['is_target'] = is_target

        if is_target:
            target_atoms.append(rec)
        elif a['is_dna']:
            dna_atoms.append(rec)
        else:
            prot_atoms.append(rec)

    return target_atoms, prot_atoms, dna_atoms


def extract_multiscale_patches(
    row_or_dict: Dict,
    radii: List[float] = RADII,
) -> Dict[float, InteractionPatch]:
    """
    Extracts nested interaction patches for each radius in `radii`.
    """
    row = dict(row_or_dict)
    pdb_path = row.get('local_pdb_path', '')
    target_chain = str(row.get('chain_id', 'A'))
    try:
        target_pos = int(row.get('pos', 1))
    except (ValueError, TypeError):
        target_pos = 1

    wt_ent = str(row.get('wt_entity', 'ALA'))
    mut_ent = str(row.get('mut_entity', 'ALA'))
    is_dna_mut = wt_ent in DNA_RESNAMES or wt_ent in ['A', 'C', 'G', 'T', 'DA', 'DC', 'DG', 'DT']

    tgt_atoms_raw, prot_atoms_raw, dna_atoms_raw = parse_pdb_full(pdb_path, target_chain, target_pos)

    # If PDB is available and target atoms exist
    if len(tgt_atoms_raw) > 0:
        mut_coords = np.array([a['coord'] for a in tgt_atoms_raw])
        origin = np.mean(mut_coords, axis=0)

        p_coords = np.array([a['coord'] for a in prot_atoms_raw]) if len(prot_atoms_raw) > 0 else np.empty((0, 3))
        d_coords = np.array([a['coord'] for a in dna_atoms_raw]) if len(dna_atoms_raw) > 0 else np.empty((0, 3))

        # Build canonical frame
        frame = compute_canonical_frame(mut_coords, p_coords, d_coords)

        patches = {}
        for r in radii:
            # Filter atoms within radius r of origin
            patch_atoms = []
            p_list = []
            d_list = []
            m_list = []
            p_res_set = set()
            d_res_set = set()

            for a in tgt_atoms_raw:
                dist = np.linalg.norm(a['coord'] - origin)
                if dist <= r or r == min(radii):  # always include mutated center
                    loc = frame.transform(a['coord'])[0]
                    rec = AtomRecord(
                        name=a['name'], element=a['element'], coord=a['coord'],
                        local_coord=loc, is_dna=a['is_dna'], is_mutated=True,
                        chain_id=a['chain_id'], resseq=a['resseq'], resname=a['resname'],
                    )
                    m_list.append(rec)
                    patch_atoms.append(rec)

            for a in prot_atoms_raw:
                dist = np.linalg.norm(a['coord'] - origin)
                if dist <= r:
                    loc = frame.transform(a['coord'])[0]
                    rec = AtomRecord(
                        name=a['name'], element=a['element'], coord=a['coord'],
                        local_coord=loc, is_dna=False, is_mutated=False,
                        chain_id=a['chain_id'], resseq=a['resseq'], resname=a['resname'],
                    )
                    p_list.append(rec)
                    patch_atoms.append(rec)
                    p_res_set.add((a['chain_id'], a['resseq'], a['resname']))

            for a in dna_atoms_raw:
                dist = np.linalg.norm(a['coord'] - origin)
                if dist <= r:
                    loc = frame.transform(a['coord'])[0]
                    rec = AtomRecord(
                        name=a['name'], element=a['element'], coord=a['coord'],
                        local_coord=loc, is_dna=True, is_mutated=False,
                        chain_id=a['chain_id'], resseq=a['resseq'], resname=a['resname'],
                    )
                    d_list.append(rec)
                    patch_atoms.append(rec)
                    d_res_set.add((a['chain_id'], a['resseq'], a['resname']))

            # Compute contact metrics
            n_p_dna_5A = 0
            min_dist = 99.0
            if len(p_coords) > 0 and len(d_coords) > 0:
                p_in_r = np.array([a.coord for a in p_list]) if len(p_list) > 0 else np.empty((0, 3))
                d_in_r = np.array([a.coord for a in d_list]) if len(d_list) > 0 else np.empty((0, 3))
                if len(p_in_r) > 0 and len(d_in_r) > 0:
                    diff = p_in_r[:, None, :] - d_in_r[None, :, :]
                    dists = np.linalg.norm(diff, axis=-1)
                    n_p_dna_5A = int(np.sum(dists < 5.0))
                    min_dist = float(np.min(dists))

            vol = (4.0 / 3.0) * np.pi * (r ** 3)
            density = len(patch_atoms) / max(vol, 1.0)

            patch = InteractionPatch(
                mutation_key=str(row.get('canonical_mutation_key', f"{row.get('pdb_id')}_{target_pos}")),
                pdb_id=str(row.get('pdb_id', '')),
                chain_id=target_chain,
                pos=target_pos,
                wt_entity=wt_ent,
                mut_entity=mut_ent,
                is_dna_mutation=is_dna_mut,
                radius=r,
                origin=origin,
                frame=frame,
                atoms=patch_atoms,
                protein_atoms=p_list,
                dna_atoms=d_list,
                mutated_atoms=m_list,
                protein_residues=sorted(list(p_res_set)),
                dna_nucleotides=sorted(list(d_res_set)),
                n_prot_atoms=len(p_list),
                n_dna_atoms=len(d_list),
                n_prot_dna_contacts_5A=n_p_dna_5A,
                min_prot_dna_dist=min_dist,
                interface_density=density,
            )
            patches[r] = patch

        return patches

    # Robust fallback: Construct synthetic/proxy patch from tabular features
    origin = np.zeros(3, dtype=np.float64)
    frame = CanonicalFrame(origin, np.eye(3), is_fallback=True)

    # Use tabular metrics if available
    d_interface = float(row.get('topo_dist_to_interface_A', 3.0))
    n_contacts = int(row.get('edge_count_protein_dna', 2))
    hbonds = float(row.get('wt_prot_dna_hbonds', 1.0))

    patches = {}
    for r in radii:
        vol = (4.0 / 3.0) * np.pi * (r ** 3)
        proxy_n = int(max(1, (r / 2.0) ** 2 * (1.0 if d_interface < r else 0.2)))
        patch = InteractionPatch(
            mutation_key=str(row.get('canonical_mutation_key', f"{row.get('pdb_id')}_{target_pos}")),
            pdb_id=str(row.get('pdb_id', '')),
            chain_id=target_chain,
            pos=target_pos,
            wt_entity=wt_ent,
            mut_entity=mut_ent,
            is_dna_mutation=is_dna_mut,
            radius=r,
            origin=origin,
            frame=frame,
            atoms=[],
            protein_atoms=[],
            dna_atoms=[],
            mutated_atoms=[],
            protein_residues=[(target_chain, target_pos, wt_ent)],
            dna_nucleotides=[],
            n_prot_atoms=proxy_n,
            n_dna_atoms=int(proxy_n * 0.5),
            n_prot_dna_contacts_5A=n_contacts,
            min_prot_dna_dist=d_interface,
            interface_density=proxy_n / max(vol, 1.0),
        )
        patches[r] = patch

    return patches
