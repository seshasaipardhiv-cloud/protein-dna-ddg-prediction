"""
Fixed Indexed Robust Atomic Graph Builder with 6 Edge Types
Corrected edge type mapping for proper RGCN downstream use
"""

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit import rdBase
import os
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Suppress RDKit warnings
rdBase.DisableLog('rdApp.error')
rdBase.DisableLog('rdApp.warning')

# Define atom feature constants
ATOM_FEATURES = {
    'hybridization_types': [
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        Chem.rdchem.HybridizationType.UNSPECIFIED
    ]
}

def check_gpu():
    """Check GPU availability and return device with detailed info"""
    print("🔧 GPU Detection:")
    print("-" * 30)
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        print(f"✅ GPU available: {gpu_name}")
        print(f"✅ CUDA version: {cuda_version}")
        print(f"✅ Total GPU memory: {total_memory:.1f} GB")
        
        try:
            test_tensor = torch.randn(10, 10).to(device)
            print(f"✅ GPU tensor creation: Success")
            print(f"✅ Current GPU memory: {torch.cuda.memory_allocated() / 1e6:.1f} MB")
            del test_tensor
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"❌ GPU tensor creation failed: {e}")
            device = torch.device('cpu')
            print("⚠️ Falling back to CPU")
    else:
        device = torch.device('cpu')
        print("⚠️ GPU not available, using CPU")
    
    print(f"🎯 Selected device: {device}")
    return device

class FixedIndexedRobustAtomicGraphBuilder:
    """
    Fixed graph builder with proper 6 edge types for RGCN
    """
    
    def __init__(self, pdb_folder: str, csv_file: str, sphere_radius: float = 10.0, device=None):
        """
        Initialize the graph builder with corrected edge types.
        
        Args:
            pdb_folder: Path to folder containing PDB files
            csv_file: Path to CSV file with PDB_ID, mutation, chain, DDG columns
            sphere_radius: Radius in Angstroms for local environment
            device: Device to use (GPU/CPU). If None, auto-detects
        """
        self.pdb_folder = pdb_folder
        self.csv_file = csv_file
        self.sphere_radius = sphere_radius
        
        if device is None:
            self.device = check_gpu()
        else:
            self.device = device
            
        print(f"🔧 Using device: {self.device}")
        
        # Load and validate CSV
        try:
            self.df = pd.read_csv(csv_file)
            print(f"📊 Loaded CSV with {len(self.df)} entries")
        except Exception as e:
            raise ValueError(f"Failed to load CSV file {csv_file}: {e}")
        
        # Validate required columns
        required_columns = ['PDB_ID', 'mutation']
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        if 'chain' not in self.df.columns:
            print("⚠️ No 'chain' column found. Using default chain 'A'")
            self.df['chain'] = 'A'
        
        if 'DDG' not in self.df.columns:
            print("⚠️ No 'DDG' column found. This is required for proper indexing.")
        else:
            print("✅ DDG column found - graphs will be properly indexed")
        
        # Store original index mapping
        self.df = self.df.reset_index(drop=False)
        if 'index' not in self.df.columns:
            self.df['original_index'] = range(len(self.df))
        else:
            self.df['original_index'] = self.df['index']
        
        print(f"📋 CSV columns: {list(self.df.columns)}")
        
        # Node type mapping (3 types)
        self.node_types = {
            'wt_residue': 0,      # Wild-type mutation residue
            'other_residue': 1,   # Other protein residues
            'nucleic_acid': 2     # DNA/RNA atoms
        }
        
        # FIXED: Edge type mapping (6 types for proper heterogeneous graph)
        # Pattern: {node_type_1}-{node_type_2}
        self.edge_types = {
            'wt_to_wt': 0,           # Within wild-type residue
            'wt_to_other': 1,        # WT residue to other protein residues
            'wt_to_nucleic': 2,      # WT residue to nucleic acid
            'other_to_other': 3,     # Between other protein residues
            'other_to_nucleic': 4,   # Other protein to nucleic acid
            'nucleic_to_nucleic': 5  # Within nucleic acid
        }
        
        print(f"\n🔍 Node Types ({len(self.node_types)}):")
        for name, idx in self.node_types.items():
            print(f"   {idx}: {name}")
        
        print(f"\n🔗 Edge Types ({len(self.edge_types)}):")
        for name, idx in self.edge_types.items():
            print(f"   {idx}: {name}")
        
        # Track build results
        self.build_results = {
            'successful': [],
            'failed': []
        }
    
    def parse_mutation(self, mutation: str) -> Tuple[str, int, str]:
        """Parse mutation string (e.g., 'A123B') into wild-type, position, mutant."""
        if len(mutation) < 3:
            raise ValueError(f"Invalid mutation format: {mutation}")
        
        wt_aa = mutation[0]
        mut_aa = mutation[-1]
        try:
            position = int(mutation[1:-1])
        except ValueError:
            raise ValueError(f"Invalid mutation format: {mutation}")
        
        return wt_aa, position, mut_aa
    
    def load_pdb_structure(self, pdb_id: str, max_attempts: int = 4) -> Optional[Chem.Mol]:
        """Load PDB structure using RDKit with multiple attempts."""
        pdb_file = os.path.join(self.pdb_folder, f"{pdb_id}.pdb")
        
        if not os.path.exists(pdb_file):
            print(f"⚠️ PDB file {pdb_file} not found")
            return None
        
        loading_configs = [
            {'removeHs': False, 'sanitize': True, 'proximityBonding': True},
            {'removeHs': True, 'sanitize': True, 'proximityBonding': True},
            {'removeHs': False, 'sanitize': False, 'proximityBonding': True},
            {'removeHs': True, 'sanitize': False, 'proximityBonding': False},
        ]
        
        for attempt, config in enumerate(loading_configs[:max_attempts]):
            try:
                rdBase.DisableLog('rdApp.*')
                mol = Chem.MolFromPDBFile(pdb_file, **config)
                
                if mol is not None and mol.GetNumAtoms() > 0:
                    rdBase.EnableLog('rdApp.*')
                    return mol
            except Exception as e:
                if attempt == max_attempts - 1:
                    print(f"❌ Error loading {pdb_id}: {e}")
                continue
        
        rdBase.EnableLog('rdApp.*')
        return None
    
    def find_residue_in_chains(self, mol: Chem.Mol, residue_num: int, 
                              preferred_chain: str = None) -> Tuple[List[int], str]:
        """Find residue atoms, checking multiple chains if necessary."""
        if preferred_chain:
            atom_indices = self.get_residue_atoms(mol, residue_num, preferred_chain)
            if atom_indices:
                return atom_indices, preferred_chain
        
        available_chains = set()
        for atom in mol.GetAtoms():
            pdb_info = atom.GetPDBResidueInfo()
            if pdb_info:
                available_chains.add(pdb_info.GetChainId())
        
        for chain in sorted(available_chains):
            atom_indices = self.get_residue_atoms(mol, residue_num, chain)
            if atom_indices:
                if chain != preferred_chain:
                    print(f"   Found residue {residue_num} in chain '{chain}'")
                return atom_indices, chain
        
        return [], None
    
    def get_residue_atoms(self, mol: Chem.Mol, residue_num: int, chain_id: str = 'A') -> List[int]:
        """Get atom indices for a specific residue."""
        atom_indices = []
        
        for atom in mol.GetAtoms():
            pdb_info = atom.GetPDBResidueInfo()
            if pdb_info and pdb_info.GetResidueNumber() == residue_num:
                if chain_id is None or pdb_info.GetChainId() == chain_id:
                    atom_indices.append(atom.GetIdx())
        
        return atom_indices
    
    def calculate_geometric_center(self, mol: Chem.Mol, atom_indices: List[int]) -> np.ndarray:
        """Calculate geometric center of specified atoms."""
        if not atom_indices:
            return np.array([0.0, 0.0, 0.0])
        
        conf = mol.GetConformer()
        coords = [conf.GetAtomPosition(idx) for idx in atom_indices]
        coords = np.array([[pos.x, pos.y, pos.z] for pos in coords])
        
        return np.mean(coords, axis=0)
    
    def get_atoms_in_sphere(self, mol: Chem.Mol, center: np.ndarray, radius: float) -> List[int]:
        """Get all atom indices within a sphere."""
        atom_indices = []
        conf = mol.GetConformer()
        
        for atom in mol.GetAtoms():
            idx = atom.GetIdx()
            pos = conf.GetAtomPosition(idx)
            atom_pos = np.array([pos.x, pos.y, pos.z])
            
            distance = np.linalg.norm(atom_pos - center)
            if distance <= radius:
                atom_indices.append(idx)
        
        return atom_indices
    
    def classify_atom_type(self, mol: Chem.Mol, atom_idx: int, wt_residue_atoms: List[int]) -> int:
        """Classify atom type based on its residue type."""
        if atom_idx in wt_residue_atoms:
            return self.node_types['wt_residue']
        
        try:
            atom = mol.GetAtomWithIdx(atom_idx)
            pdb_info = atom.GetPDBResidueInfo()
            
            if pdb_info:
                residue_name = pdb_info.GetResidueName().strip()
                nucleic_residues = {'DA', 'DG', 'DC', 'DT', 'A', 'G', 'C', 'U'}
                if residue_name in nucleic_residues:
                    return self.node_types['nucleic_acid']
        except:
            pass
        
        return self.node_types['other_residue']
    
    def atom_to_feature_vector(self, atom: Chem.Atom) -> np.ndarray:
        """Convert atom to feature vector."""
        try:
            atomic_num = atom.GetAtomicNum()
            degree = atom.GetDegree()
            formal_charge = atom.GetFormalCharge()
            is_aromatic = 1 if atom.GetIsAromatic() else 0
            implicit_hs = atom.GetNumImplicitHs()
            
            try:
                hyb_type = atom.GetHybridization()
                hyb_onehot = [1 if hyb_type == t else 0 for t in ATOM_FEATURES['hybridization_types']]
            except:
                hyb_onehot = [0] * (len(ATOM_FEATURES['hybridization_types']) - 1) + [1]
            
            features = [
                float(atomic_num),
                float(degree), 
                float(formal_charge),
                float(is_aromatic),
                float(implicit_hs)
            ] + [float(x) for x in hyb_onehot]
            
            return np.array(features, dtype=np.float32)
        except Exception as e:
            default_features = [6.0, 0.0, 0.0, 0.0, 0.0] + [0.0] * (len(ATOM_FEATURES['hybridization_types']) - 1) + [1.0]
            return np.array(default_features, dtype=np.float32)
    
    def determine_edge_type(self, mol: Chem.Mol, atom1_idx: int, atom2_idx: int, 
                          wt_residue_atoms: List[int]) -> int:
        """
        FIXED: Determine edge type between two atoms using proper 6-type classification.
        """
        type1 = self.classify_atom_type(mol, atom1_idx, wt_residue_atoms)
        type2 = self.classify_atom_type(mol, atom2_idx, wt_residue_atoms)
        
        # Create sorted tuple for consistent edge typing
        node_types_sorted = tuple(sorted([type1, type2]))
        
        # Map to edge types
        # 0: wt_residue, 1: other_residue, 2: nucleic_acid
        
        if node_types_sorted == (0, 0):  # Both wt_residue
            return self.edge_types['wt_to_wt']
        elif node_types_sorted == (0, 1):  # wt_residue and other_residue
            return self.edge_types['wt_to_other']
        elif node_types_sorted == (0, 2):  # wt_residue and nucleic_acid
            return self.edge_types['wt_to_nucleic']
        elif node_types_sorted == (1, 1):  # Both other_residue
            return self.edge_types['other_to_other']
        elif node_types_sorted == (1, 2):  # other_residue and nucleic_acid
            return self.edge_types['other_to_nucleic']
        elif node_types_sorted == (2, 2):  # Both nucleic_acid
            return self.edge_types['nucleic_to_nucleic']
        else:
            # Fallback (shouldn't happen)
            return self.edge_types['other_to_other']
    
    def build_edges(self, mol: Chem.Mol, atom_indices: List[int], wt_residue_atoms: List[int], 
                   distance_threshold: float = 4.0) -> Tuple[List[List[int]], List[int]]:
        """Build edges based on atomic distances and types."""
        edges = []
        edge_types = []
        conf = mol.GetConformer()
        
        # Add covalent bonds
        for bond in mol.GetBonds():
            idx1 = bond.GetBeginAtomIdx()
            idx2 = bond.GetEndAtomIdx()
            
            if idx1 in atom_indices and idx2 in atom_indices:
                edge_type = self.determine_edge_type(mol, idx1, idx2, wt_residue_atoms)
                edges.append([idx1, idx2])
                edges.append([idx2, idx1])
                edge_types.extend([edge_type, edge_type])
        
        # Add spatial proximity edges
        for i, idx1 in enumerate(atom_indices):
            for idx2 in atom_indices[i+1:]:
                try:
                    if mol.GetBondBetweenAtoms(idx1, idx2) is not None:
                        continue
                except:
                    pass
                
                try:
                    pos1 = conf.GetAtomPosition(idx1)
                    pos2 = conf.GetAtomPosition(idx2)
                    
                    distance = np.linalg.norm(
                        np.array([pos1.x, pos1.y, pos1.z]) - 
                        np.array([pos2.x, pos2.y, pos2.z])
                    )
                    
                    if distance <= distance_threshold:
                        edge_type = self.determine_edge_type(mol, idx1, idx2, wt_residue_atoms)
                        edges.append([idx1, idx2])
                        edges.append([idx2, idx1])
                        edge_types.extend([edge_type, edge_type])
                except:
                    continue
        
        return edges, edge_types
    
    def build_graph(self, original_index: int, pdb_id: str, mutation: str, chain_id: str = 'A', 
                   ddg_value: float = None) -> Optional[Data]:
        """Build atomic graph with proper 6 edge types."""
        try:
            wt_aa, position, mut_aa = self.parse_mutation(mutation)
            
            mol = self.load_pdb_structure(pdb_id)
            if mol is None:
                return None
            
            wt_residue_atoms, actual_chain = self.find_residue_in_chains(mol, position, chain_id)
            if not wt_residue_atoms:
                print(f"⚠️ Could not find residue {position} in any chain for {pdb_id}")
                return None
            
            wt_center = self.calculate_geometric_center(mol, wt_residue_atoms)
            sphere_atoms = self.get_atoms_in_sphere(mol, wt_center, self.sphere_radius)
            
            if not sphere_atoms:
                return None
            
            atom_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sphere_atoms)}
            
            # Build node features and types
            node_features = []
            node_types = []
            
            for atom_idx in sphere_atoms:
                try:
                    atom = mol.GetAtomWithIdx(atom_idx)
                    feature_vec = self.atom_to_feature_vector(atom)
                    node_type = self.classify_atom_type(mol, atom_idx, wt_residue_atoms)
                    
                    node_features.append(feature_vec)
                    node_types.append(node_type)
                except Exception as e:
                    continue
            
            if not node_features:
                return None
            
            # Build edges with corrected typing
            edges, edge_types = self.build_edges(mol, sphere_atoms, wt_residue_atoms)
            
            # Remap edge indices
            remapped_edges = []
            valid_edge_types = []
            
            for i, edge in enumerate(edges):
                try:
                    remapped_edge = [atom_mapping[edge[0]], atom_mapping[edge[1]]]
                    remapped_edges.append(remapped_edge)
                    if i < len(edge_types):
                        valid_edge_types.append(edge_types[i])
                except KeyError:
                    continue
            
            if not remapped_edges:
                return None
            
            # Convert to tensors
            x = torch.tensor(np.array(node_features), dtype=torch.float32).to(self.device)
            edge_index = torch.tensor(remapped_edges, dtype=torch.long).t().contiguous().to(self.device)
            node_types_tensor = torch.tensor(node_types, dtype=torch.long).to(self.device)
            edge_types_tensor = torch.tensor(valid_edge_types, dtype=torch.long).to(self.device)
            
            # Create PyG Data object
            data = Data(
                x=x,
                edge_index=edge_index,
                node_type=node_types_tensor,
                edge_type=edge_types_tensor,
                original_index=original_index,
                pdb_id=pdb_id,
                mutation=mutation,
                wt_aa=wt_aa,
                position=position,
                mut_aa=mut_aa,
                chain=actual_chain,
                ddg=ddg_value if ddg_value is not None else 0.0
            )
            
            if ddg_value is not None:
                data.y = torch.tensor([ddg_value], dtype=torch.float32).to(self.device)
            
            return data
        except Exception as e:
            print(f"❌ Error building graph for {pdb_id}, {mutation}: {e}")
            return None
    
    def build_all_graphs(self, batch_process: bool = True, batch_size: int = 1) -> Tuple[List[Data], pd.DataFrame]:
        """Build graphs for all entries."""
        graphs = []
        results_records = []
        total_entries = len(self.df)
        successful_count = 0
        failed_count = 0
        
        print(f"🚀 Processing {total_entries} entries on {self.device}...")
        
        for idx, row in self.df.iterrows():
            original_idx = row['original_index']
            chain = row.get('chain', 'A')
            ddg_val = row.get('DDG', None)
            
            if idx % 10 == 0:
                print(f"   {idx+1}/{total_entries}: {row['PDB_ID']} - {row['mutation']}")
            
            graph = self.build_graph(
                original_index=original_idx,
                pdb_id=row['PDB_ID'], 
                mutation=row['mutation'], 
                chain_id=chain,
                ddg_value=ddg_val
            )
            
            result_record = {
                'original_index': original_idx,
                'graph_index': len(graphs) if graph is not None else -1,
                'pdb_id': row['PDB_ID'],
                'mutation': row['mutation'],
                'chain': chain,
                'ddg': ddg_val,
                'success': graph is not None,
                'failure_reason': None if graph is not None else "Graph building failed"
            }
            results_records.append(result_record)
            
            if graph is not None:
                graphs.append(graph)
                successful_count += 1
            else:
                failed_count += 1
        
        results_df = pd.DataFrame(results_records)
        
        print(f"\n📊 Graph building completed:")
        print(f"✅ Successfully built: {successful_count} graphs")
        print(f"❌ Failed: {failed_count} graphs")
        print(f"📈 Success rate: {successful_count/total_entries*100:.1f}%")
        
        return graphs, results_df
    
    def save_graphs_with_index_mapping(self, graphs: List[Data], results_df: pd.DataFrame, 
                                     output_file: str = "test.pt",
                                     mapping_file: str = "test.csv"):
        """Save graphs and index mapping."""
        print(f"\n💾 Saving {len(graphs)} graphs...")
        
        if graphs and self.device.type == 'cuda':
            print("📄 Moving graphs to CPU for saving...")
            cpu_graphs = [graph.to('cpu') for graph in graphs]
            torch.save(cpu_graphs, output_file)
        else:
            torch.save(graphs, output_file)
        
        print(f"✅ Graphs saved to '{output_file}'")
        
        results_df.to_csv(mapping_file, index=False)
        print(f"✅ Index mapping saved to '{mapping_file}'")
        
        return output_file, mapping_file


if __name__ == "__main__":
    device = check_gpu()
    
    print("\n" + "="*60)
    print("FIXED GRAPH BUILDER - 6 Edge Types for RGCN")
    print("="*60)
    
    builder = FixedIndexedRobustAtomicGraphBuilder(
        pdb_folder="PDBs",
        csv_file="mutation.csv",
        sphere_radius=10.0,
        device=device
    )
    
    graphs, results_df = builder.build_all_graphs()
    
    if graphs:
        # Analyze edge type distribution
        edge_type_counts = {}
        for graph in graphs:
            for et in graph.edge_type.cpu().numpy():
                edge_type_counts[et] = edge_type_counts.get(et, 0) + 1
        
        print(f"\n📊 Edge Type Distribution:")
        for et_name, et_idx in sorted(builder.edge_types.items(), key=lambda x: x[1]):
            count = edge_type_counts.get(et_idx, 0)
            print(f"   {et_idx}: {et_name:20s} - {count:6d} edges")
        
        builder.save_graphs_with_index_mapping(graphs, results_df)
        
        print(f"\n🎉 Complete! Graphs ready for RGCN training.")
