"""
19_build_interaction_dataset.py
Compiles the unified protein-DNA interaction dataset (Tier C: Interaction Supervision, Tier D: Structural Pretraining).
Calculates structural interface contacts (d < 5.0 Å) for locally available PDB complexes,
and establishes the modern multi-scale interface feature queue for downstream graph representation learning.
Exports data/unified_2026/protein_dna_interactions.csv and .parquet.
"""

import os
import glob
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch

DNA_RESIDUES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T'}

def get_pdb_path(pdb_id):
    for p in [
        f"data/raw/pdb/{pdb_id.lower()}.pdb",
        f"data/raw/pdb/{pdb_id.upper()}.pdb",
        f"data/raw/expanded_pdbs/{pdb_id.lower()}.pdb",
        f"data/raw/expanded_pdbs/{pdb_id.upper()}.pdb",
        f"data/temp/PEMPNI/WT_PDB/{pdb_id.upper()}.pdb",
        f"data/temp/PEMPNI/WT_PDB/{pdb_id.lower()}.pdb"
    ]:
        if os.path.exists(p):
            return p
    return None

def compute_interface_metrics(pdb_id, parser):
    p = get_pdb_path(pdb_id)
    if not p:
        return None
    try:
        struct = parser.get_structure(pdb_id, p)
        model = struct[0]
        
        prot_atoms = []
        dna_atoms = []
        
        for atom in model.get_atoms():
            res = atom.get_parent()
            if res.id[0] != ' ':
                continue
            rname = res.get_resname().strip().upper()
            if rname in DNA_RESIDUES:
                dna_atoms.append(atom)
            else:
                prot_atoms.append(atom)
                
        if not prot_atoms or not dna_atoms:
            return None
            
        ns = NeighborSearch(dna_atoms)
        contact_atoms = 0
        min_dist = 999.0
        contact_residues = set()
        contact_bases = set()

        for pa in prot_atoms:
            close_dna = ns.search(pa.coord, 5.0)
            if close_dna:
                contact_atoms += len(close_dna)
                contact_residues.add((pa.get_parent().get_parent().id, pa.get_parent().id[1]))
                for da in close_dna:
                    contact_bases.add((da.get_parent().get_parent().id, da.get_parent().id[1]))
                    d = np.linalg.norm(pa.coord - da.coord)
                    if d < min_dist:
                        min_dist = float(d)

        return {
            "contact_count_5A": contact_atoms,
            "min_interface_dist_A": min_dist if min_dist < 900.0 else None,
            "interface_residue_count": len(contact_residues),
            "interface_nucleotide_count": len(contact_bases),
            "interface_graph_avg_degree": round(contact_atoms / max(1, len(contact_residues)), 2)
        }
    except Exception:
        return None

def build_interaction_dataset():
    print("=== [STEP 19] Building Master Protein-DNA Interaction Dataset ===")
    
    in_path = "data/unified_2026/interaction_observations_normalized.csv"
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Missing {in_path}")
    
    int_obs = pd.read_csv(in_path)
    print(f"Loaded {len(int_obs)} interaction observations across {int_obs['pdb_id'].nunique()} PDB complexes.")

    parser = PDBParser(QUIET=True)
    
    # Group by PDB ID to create canonical interaction complex records
    grouped = int_obs.groupby("pdb_id")
    canonical_interactions = []

    for pdb, grp in grouped:
        sources = ";".join(sorted(grp["source_id"].astype(str).unique()))
        datasets = ";".join(sorted(grp["dataset_name"].astype(str).unique()))
        
        # Check affinity label
        aff_rows = grp.dropna(subset=["normalized_label"])
        has_affinity = len(aff_rows) > 0
        dg_val = float(aff_rows["normalized_label"].iloc[0]) if has_affinity else None
        tier = "Tier_C_Interaction_Supervision" if has_affinity else "Tier_D_Structural_Pretraining"

        # Compute interface metrics if structure available
        metrics = compute_interface_metrics(pdb, parser)
        if metrics is None:
            metrics = {
                "contact_count_5A": None,
                "min_interface_dist_A": None,
                "interface_residue_count": None,
                "interface_nucleotide_count": None,
                "interface_graph_avg_degree": None
            }

        rec = {
            "pdb_id": pdb,
            "chain_id": grp["chain_id"].iloc[0],
            "partner_chain_ids": grp["partner_chain_ids"].iloc[0],
            "interaction_type": grp["interaction_type"].iloc[0],
            "dataset_tier": tier,
            "has_affinity_label": has_affinity,
            "experimental_dg_kcal_mol": dg_val,
            "dg_standard_state": "1M standard state" if has_affinity else "none",
            "contact_count_5A": metrics["contact_count_5A"],
            "min_interface_dist_A": metrics["min_interface_dist_A"],
            "interface_residue_count": metrics["interface_residue_count"],
            "interface_nucleotide_count": metrics["interface_nucleotide_count"],
            "interface_graph_avg_degree": metrics["interface_graph_avg_degree"],
            # Multiscale physical features queue
            "hbond_count_queue": None,
            "salt_bridge_count_queue": None,
            "stacking_interaction_queue": None,
            "interface_sasa_A2_queue": None,
            "buried_sasa_A2_queue": None,
            "electrostatic_coulomb_queue": None,
            "vdw_lennard_jones_queue": None,
            "sources_combined": sources,
            "datasets_combined": datasets,
            "temperature_k": float(grp["temperature_k"].iloc[0]) if pd.notnull(grp["temperature_k"].iloc[0]) else 298.15,
            "ph": float(grp["ph"].iloc[0]) if pd.notnull(grp["ph"].iloc[0]) else 7.0,
            "experimental_method": grp["experimental_method"].iloc[0]
        }
        canonical_interactions.append(rec)

    int_df = pd.DataFrame(canonical_interactions)

    # String cast for parquet serialization
    str_cols = ["pdb_id", "chain_id", "partner_chain_ids", "interaction_type", "dataset_tier",
                "dg_standard_state", "sources_combined", "datasets_combined", "experimental_method"]
    for sc in str_cols:
        if sc in int_df.columns:
            int_df[sc] = int_df[sc].fillna("").astype(str)

    out_csv = "data/unified_2026/protein_dna_interactions.csv"
    out_parquet = "data/unified_2026/protein_dna_interactions.parquet"
    int_df.to_csv(out_csv, index=False)
    int_df.to_parquet(out_parquet, index=False)

    print(f"Saved master protein-DNA interaction dataset: {out_csv} and {out_parquet} ({len(int_df)} complexes).")
    print(f"  Tier C Interaction Supervision (with experimental ΔG°): {(int_df['dataset_tier']=='Tier_C_Interaction_Supervision').sum()}")
    print(f"  Tier D Structural Pretraining (without affinity):        {(int_df['dataset_tier']=='Tier_D_Structural_Pretraining').sum()}")
    print(f"  Complexes with verified computed interface contacts:     {int_df['contact_count_5A'].dropna().count()}\n")

    return int_df


if __name__ == "__main__":
    build_interaction_dataset()
