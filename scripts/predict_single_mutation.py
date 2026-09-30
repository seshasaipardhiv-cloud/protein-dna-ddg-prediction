"""
Inference Script for 3D CNN Mutation-Aware Protein-DNA Binding Affinity Prediction.
Given a PDB ID, chain, residue position, and target mutant amino acid,
constructs the 3D mutant representation and outputs predicted ΔΔG (kcal/mol).
"""

import os
import sys
import argparse
import numpy as np

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.sidechain_modeler import SidechainModeler
from src.preprocessing.voxelizer import Voxelizer

def predict_mutation(pdb_file, chain_id, res_num, mutant_1letter, checkpoint_path, device='cpu'):
    try:
        import torch
        from src.models.cnn3d import ProteinDNA3DCNN
    except ImportError:
        print("Error: PyTorch must be installed for prediction.")
        return None

    if not os.path.exists(pdb_file):
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    device = torch.device(device)

    # 1. Model mutant and extract coordinates
    modeler = SidechainModeler()
    voxelizer = Voxelizer(box_size=20.0, voxel_size=1.0)

    pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
    struct = modeler.parser.get_structure(pdb_name, pdb_file)

    ca_coord, target_res, surrounding_atoms = modeler.extract_complex_atoms(
        struct, chain_id, res_num, radius=18.0
    )

    if ca_coord is None:
        raise ValueError(f"Residue {chain_id}:{res_num} not found or missing CA atom.")

    wt_3 = target_res.get_resname().strip().upper()
    print(f"Target Residue: {wt_3} at Chain {chain_id}, Position {res_num} -> Mutating to: {mutant_1letter.upper()}")

    mut_atoms, status = modeler.model_mutant(target_res, mutant_1letter, surrounding_atoms, ca_coord)
    if status != "SUCCESS":
        raise RuntimeError(f"Side-chain modeling failed: {status}")

    # Build mutant complex atoms
    target_seq = target_res.id[1]
    other_atoms = [
        a for a in surrounding_atoms
        if not (a['chain'] == chain_id and a['resseq'] == target_seq)
    ]
    mutant_complex_atoms = list(other_atoms)
    for ma in mut_atoms:
        mutant_complex_atoms.append({
            'element': ma['element'],
            'coord': ma['coord'],
            'is_dna': False
        })

    # 2. Voxelize
    v_wt, v_mut, v_diff = voxelizer.build_sample_representations(
        surrounding_atoms, mutant_complex_atoms, ca_coord
    )

    # 3. Load Model
    model = ProteinDNA3DCNN(in_channels=8, conv_channels=[32, 64, 128], fc_hidden=64, dropout=0.0)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # 4. Predict
    tensor = torch.from_numpy(v_diff).unsqueeze(0).float().to(device) # shape (1, 8, 20, 20, 20)
    with torch.no_grad():
        pred_ddg = model(tensor).item()

    stability = "Destabilizing (weakens binding)" if pred_ddg > 0 else "Stabilizing (strengthens binding)"
    print(f"\nPredicted ΔΔG: {pred_ddg:+.3f} kcal/mol [{stability}]")
    return pred_ddg

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict ΔΔG for a single protein mutation.")
    parser.add_argument("--pdb", type=str, required=True, help="Path to wild-type PDB file")
    parser.add_argument("--chain", type=str, required=True, help="Protein chain ID")
    parser.add_argument("--resnum", type=int, required=True, help="Residue sequence number")
    parser.add_argument("--mutant", type=str, required=True, help="1-letter mutant amino acid")
    parser.add_argument("--checkpoint", type=str, default="results/cnn/checkpoints/best_model.pt", help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")

    args = parser.parse_args()
    predict_mutation(args.pdb, args.chain, args.resnum, args.mutant, args.checkpoint, args.device)
