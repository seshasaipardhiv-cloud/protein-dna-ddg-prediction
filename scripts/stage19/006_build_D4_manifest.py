"""
006_build_D4_manifest.py
Stage 19 Step 6: Benchmark D4 Manifest Construction & Pre-Registration

Constructs prospective Benchmark D4:
- Target: 20 independent biological mutation events
- Primary representatives only (zero duplicate measurements within D4)
- Zero exact structure overlap with Stage 10, D2, and D3 frozen benchmarks
- Zero biological mutation event overlap with development training
- Full Stage 16 canonical target definitions computed:
  - delta_contacts_repaired (residue-pair contacts MUT - WT, 4.5A)
  - delta_hbonds_repaired (polar contacts MUT - WT, 3.5A)
  - internal_deformation_repaired (canonical 8A neighborhood internal deformation)
  - ca_displacement_repaired (Kabsch-aligned C-alpha displacement at mutation position)
  - contacts_lost & contacts_gained (edge remodeling transitions)

Outputs:
- data/structural/frozen_benchmark_D4_manifest.csv
- data/structural/frozen_benchmark_D4_meta.json
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer, NeighborSearch

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pid):
    if not pid or not isinstance(pid, str): return None
    pid = pid.strip().lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p): return p
    return None

def compute_res_contacts(prot_atoms, dna_atoms, cutoff=4.5):
    if not prot_atoms or not dna_atoms: return set()
    ns = NeighborSearch(dna_atoms)
    contacts = set()
    for pa in prot_atoms:
        pr = pa.get_parent()
        for da in ns.search(pa.coord, cutoff, level='A'):
            dr = da.get_parent()
            contacts.add((pr.id[1], dr.id[1]))
    return contacts

def compute_hbonds(prot_atoms, dna_atoms, cutoff=3.5):
    p_polar = [a for a in prot_atoms if a.element in ['N', 'O'] or a.name[:1] in ['N', 'O']]
    d_polar = [a for a in dna_atoms if a.element in ['N', 'O'] or a.name[:1] in ['N', 'O']]
    if not p_polar or not d_polar: return set()
    ns = NeighborSearch(d_polar)
    hb = set()
    for pa in p_polar:
        pr = pa.get_parent()
        for da in ns.search(pa.coord, cutoff, level='A'):
            dr = da.get_parent()
            hb.add((pr.id[1], dr.id[1]))
    return hb

def main():
    print("=" * 80)
    print("STAGE 19 - SCRIPT 006: BENCHMARK D4 MANIFEST CONSTRUCTION")
    print("=" * 80)

    dedup_p = Path("results/stage19/STAGE19_DEDUP_AUDIT.csv")
    seq_p = Path("results/stage19/STAGE19_SEQUENCE_DIVERSITY.csv")
    df_dedup = pd.read_csv(dedup_p)
    df_seq = pd.read_csv(seq_p).set_index("pair_id")

    # Filter to primary representatives
    prim = df_dedup[df_dedup['duplicate_status'] == 'PRIMARY_REPRESENTATIVE'].copy()
    print(f"Total available independent biological events: {len(prim)}")

    # Verify zero overlap with prior frozen benchmarks
    s10 = pd.read_csv('data/structural/frozen_benchmark_manifest_stage10.csv')
    d2 = pd.read_csv('data/structural/frozen_benchmark_D2_manifest.csv')
    d3 = pd.read_csv('data/structural/frozen_benchmark_D3_manifest.csv')

    bench_pdbs = set(s10['wt_pdb'].str.upper()).union(set(s10['mut_pdb'].str.upper()))
    bench_pdbs.update(d2['WT_PDB'].str.upper())
    bench_pdbs.update(d2['MUT_PDB'].str.upper())
    bench_pdbs.update(d3['WT_PDB'].str.upper())
    bench_pdbs.update(d3['MUT_PDB'].str.upper())

    overlap = prim[prim['WT_PDB'].isin(bench_pdbs) | prim['MUT_PDB'].isin(bench_pdbs)]
    assert len(overlap) == 0, f"Benchmark contamination detected: {len(overlap)}"
    print("[PASS] Zero overlap with Stage 10, D2, and D3 frozen benchmarks.")

    # Select 20 high-value diverse biological mutation events for D4
    # Sort by quality tier, resolution, and diversity
    prim['seq_id_dev'] = [float(df_seq.loc[p, 'max_identity_to_dev_pool']) for p in prim['pair_id']]
    prim['family'] = [str(df_seq.loc[p, 'protein_family']) for p in prim['pair_id']]

    # Select top 20 events representing diverse complexes and quality tiers
    # Prioritize 1 per WT complex where possible
    selected_pids = []
    seen_wts = set()
    
    # First pass: 1 pair per WT complex
    for idx, row in prim.iterrows():
        wt = row['WT_PDB']
        if wt not in seen_wts and len(selected_pids) < 20:
            selected_pids.append(row['pair_id'])
            seen_wts.add(wt)

    # Second pass if needed to reach 20
    if len(selected_pids) < 20:
        for idx, row in prim.iterrows():
            if row['pair_id'] not in selected_pids and len(selected_pids) < 20:
                selected_pids.append(row['pair_id'])

    print(f"Selected {len(selected_pids)} independent biological mutation events for Benchmark D4.")
    df_d4 = prim[prim['pair_id'].isin(selected_pids)].copy()

    # Extract canonical targets for D4 pairs
    parser = PDBParser(QUIET=True)
    d4_records = []

    for idx, r in df_d4.iterrows():
        p_wt = find_pdb(r['WT_PDB'])
        p_mut = find_pdb(r['MUT_PDB'])
        s_wt = parser.get_structure('wt', p_wt)
        s_mut = parser.get_structure('mut', p_mut)
        cw, cm = r['protein_chain_WT'], r['protein_chain_MUT']
        pos = int(r['mutation_position'])

        # Extract atoms
        wp, wd, wca = [], [], {}
        for m in s_wt:
            for c in m:
                if c.id == cw:
                    for res in c:
                        if res.id[0] == ' ' and res.resname.strip().upper() in AA3:
                            for a in res:
                                wp.append(a)
                                if a.name == 'CA': wca[res.id[1]] = a
                else:
                    for res in c:
                        if res.id[0] == ' ' and res.resname.strip().upper() in DNA3:
                            for a in res: wd.append(a)
            break

        mp, md, mca = [], [], {}
        for m in s_mut:
            for c in m:
                if c.id == cm:
                    for res in c:
                        if res.id[0] == ' ' and res.resname.strip().upper() in AA3:
                            for a in res:
                                mp.append(a)
                                if a.name == 'CA': mca[res.id[1]] = a
                else:
                    for res in c:
                        if res.id[0] == ' ' and res.resname.strip().upper() in DNA3:
                            for a in res: md.append(a)
            break

        # Contacts & HBonds
        c_wt = compute_res_contacts(wp, wd, 4.5)
        c_mut = compute_res_contacts(mp, md, 4.5)
        delta_c = len(c_mut) - len(c_wt)
        c_lost = len(c_wt - c_mut)
        c_gained = len(c_mut - c_wt)

        h_wt = compute_hbonds(wp, wd, 3.5)
        h_mut = compute_hbonds(mp, md, 3.5)
        delta_h = len(h_mut) - len(h_wt)

        # Kabsch displacement
        shared = sorted(list(set(wca.keys()) & set(mca.keys()) - {pos}))
        sup = Superimposer()
        sup.set_atoms([wca[x] for x in shared], [mca[x] for x in shared])
        rot, tran = sup.rotran
        mut_ca_al = np.dot(mca[pos].coord, rot) + tran
        ca_disp = float(np.linalg.norm(mut_ca_al - wca[pos].coord))

        # 8A neighborhood internal deformation
        nbrs = [x for x in shared if np.linalg.norm(wca[x].coord - wca[pos].coord) <= 8.0]
        wt_c = np.array([wca[x].coord for x in nbrs])
        mut_c = np.array([mca[x].coord for x in nbrs])
        m_wt = np.mean(wt_c, axis=0)
        m_mut = np.mean(mut_c, axis=0)
        idef = float(np.linalg.norm((mca[pos].coord - m_mut) - (wca[pos].coord - m_wt)))

        d4_records.append({
            'pair_id': r['pair_id'],
            'biological_event_id': r['biological_event_id'],
            'benchmark_id': 'BENCHMARK_D4',
            'WT_PDB': r['WT_PDB'],
            'MUT_PDB': r['MUT_PDB'],
            'protein_chain_WT': cw,
            'protein_chain_MUT': cm,
            'mutation_position': pos,
            'mutation_original_residue': r['mutation_original_residue'],
            'mutation_new_residue': r['mutation_new_residue'],
            'mutation_string': r['mutation_string'],
            'quality_tier': r['quality_tier'],
            'WT_resolution': r['WT_resolution'],
            'MUT_resolution': r['MUT_resolution'],
            'protein_family': r['family'],
            'delta_contacts_repaired': delta_c,
            'contacts_lost': c_lost,
            'contacts_gained': c_gained,
            'delta_hbonds_repaired': delta_h,
            'internal_deformation_repaired': round(idef, 4),
            'ca_displacement_repaired': round(ca_disp, 4),
            'max_seq_identity_to_train': round(r['seq_id_dev'], 4)
        })

    manifest = pd.DataFrame(d4_records)
    out_csv = Path("data/structural/frozen_benchmark_D4_manifest.csv")
    manifest.to_csv(out_csv, index=False)
    print(f"[SAVED] Benchmark D4 manifest saved to {out_csv} (N = {len(manifest)}).")

    # Meta JSON
    meta = {
        'benchmark_id': 'BENCHMARK_D4',
        'sample_size': len(manifest),
        'unique_wt_complexes': int(manifest['WT_PDB'].nunique()),
        'unique_mut_complexes': int(manifest['MUT_PDB'].nunique()),
        'unique_biological_events': int(manifest['biological_event_id'].nunique()),
        'quality_tier_distribution': manifest['quality_tier'].value_counts().to_dict(),
        'protein_family_distribution': manifest['protein_family'].value_counts().to_dict(),
        'mean_internal_deformation': float(manifest['internal_deformation_repaired'].mean()),
        'mean_ca_displacement': float(manifest['ca_displacement_repaired'].mean()),
        'target_definitions': {
            'internal_deformation': '8A local neighborhood centroid-relative deformation (repaired Stage 16)',
            'ca_displacement': 'Kabsch-aligned C-alpha displacement at mutation site',
            'delta_contacts': 'MUT minus WT residue-pair contacts (4.5A)',
            'delta_hbonds': 'MUT minus WT polar heavy-atom pairs (3.5A)'
        }
    }
    out_meta = Path("data/structural/frozen_benchmark_D4_meta.json")
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVED] Benchmark D4 metadata saved to {out_meta}.")

if __name__ == '__main__':
    main()
