"""
Independent Test Set Prediction for RGCN + ESM-2 DDG Prediction
Loads trained models from 5-fold CV and makes predictions on separate test set

Features:
- Loads pre-trained models from CV experiments
- Generates ESM-2 embeddings for test samples
- Makes predictions using all 5 fold models (ensemble)
- Evaluates performance: PCC, RMSE, MAE
- Generates detailed reports and visualizations
"""

import torch
import torch.nn as nn
from torch_geometric.data import DataLoader, Batch
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime
from typing import List, Tuple, Dict, Optional
import warnings
from Bio.PDB import PDBParser, PPBuilder
from tqdm import tqdm
import esm
import re
warnings.filterwarnings('ignore')

# Import your RGCN modules
from rgcn_graft_pipeline import RGCNDDGPredictor


class SequenceExtractor:
    """Extract sequences from PDB files"""
    
    def __init__(self, pdb_dir='PDBs'):
        self.pdb_dir = Path(pdb_dir)
        self.parser = PDBParser(QUIET=True)
        self.ppb = PPBuilder()
        
        # Standard amino acid mapping
        self.aa_map = {
            'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
            'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
            'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
            'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
        }
        
        print(f"✅ SequenceExtractor initialized with PDB directory: {self.pdb_dir}")
    
    def extract_chain_sequence(self, pdb_id: str, chain_id: str) -> Optional[Tuple[str, Dict[int, int]]]:
        """Extract sequence from specific chain in PDB file"""
        pdb_file = self.pdb_dir / f"{pdb_id}.pdb"
        
        if not pdb_file.exists():
            pdb_file = self.pdb_dir / f"{pdb_id}.ent"
            if not pdb_file.exists():
                return None, None
        
        try:
            structure = self.parser.get_structure(pdb_id, pdb_file)
            
            for model in structure:
                for chain in model:
                    if chain.id == chain_id:
                        sequence = []
                        residue_map = {}
                        seq_idx = 0
                        
                        for residue in chain:
                            if residue.id[0] != ' ':
                                continue
                            
                            resname = residue.resname.strip()
                            if resname in self.aa_map:
                                aa = self.aa_map[resname]
                                sequence.append(aa)
                                pdb_resnum = residue.id[1]
                                residue_map[pdb_resnum] = seq_idx
                                seq_idx += 1
                        
                        if sequence:
                            return ''.join(sequence), residue_map
            
            return None, None
            
        except Exception as e:
            return None, None
    
    def parse_mutation(self, mutation_str: str) -> Tuple[str, int, str]:
        """Parse mutation string into (wild_type, position, mutant)"""
        mutation_str = mutation_str.strip()
        
        # Pattern 1: Single letter (A123V)
        pattern1 = r'^([A-Z])(\d+)([A-Z])$'
        match = re.match(pattern1, mutation_str)
        if match:
            return match.group(1), int(match.group(2)), match.group(3)
        
        # Pattern 2: Three letter (ALA123VAL)
        pattern2 = r'^([A-Z]{3})(\d+)([A-Z]{3})$'
        match = re.match(pattern2, mutation_str)
        if match:
            wt_3 = match.group(1)
            pos = int(match.group(2))
            mut_3 = match.group(3)
            
            reverse_map = {v: k for k, v in self.aa_map.items()}
            wt = reverse_map.get(wt_3, wt_3[0])
            mut = reverse_map.get(mut_3, mut_3[0])
            return wt, pos, mut
        
        # Pattern 3: Mixed format
        pattern3 = r'^([A-Z]{1,3})(\d+)([A-Z]{1,3})$'
        match = re.match(pattern3, mutation_str)
        if match:
            wt_code = match.group(1)
            pos = int(match.group(2))
            mut_code = match.group(3)
            
            if len(wt_code) == 3:
                wt = self.aa_map.get(wt_code, wt_code[0])
            else:
                wt = wt_code
            
            if len(mut_code) == 3:
                mut = self.aa_map.get(mut_code, mut_code[0])
            else:
                mut = mut_code
            
            return wt, pos, mut
        
        raise ValueError(f"Cannot parse mutation: {mutation_str}")
    
    def get_context_window(self, sequence: str, position: int, 
                          window_size: int = 200) -> Tuple[str, int]:
        """Extract context window around mutation position"""
        pos_idx = position - 1
        half_window = window_size // 2
        start = max(0, pos_idx - half_window)
        end = min(len(sequence), pos_idx + half_window)
        
        context_seq = sequence[start:end]
        mut_pos_in_context = pos_idx - start
        
        return context_seq, mut_pos_in_context


class ESM2EmbeddingGenerator:
    """Generate ESM-2 embeddings for protein sequences"""
    
    def __init__(self, model_name='esm2_t33_650M_UR50D', device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"📦 Loading ESM-2 model: {model_name}...")
        self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.batch_converter = self.alphabet.get_batch_converter()
        self.embedding_dim = 1280
        self.num_layers = 33
        
        print(f"✅ ESM-2 model loaded on {self.device}")
    
    def get_embeddings(self, sequences: List[Tuple[str, str]], 
                      layer: int = 33) -> torch.Tensor:
        """Generate embeddings for sequences"""
        self.model.eval()
        
        with torch.no_grad():
            batch_labels, batch_strs, batch_tokens = self.batch_converter(sequences)
            batch_tokens = batch_tokens.to(self.device)
            
            results = self.model(batch_tokens, repr_layers=[layer], return_contacts=False)
            embeddings = results['representations'][layer]
            embeddings = embeddings[:, 1:-1, :]
            
        return embeddings
    
    def get_context_embedding(self, sequence: str, 
                            method: str = 'mean',
                            layer: int = 33) -> torch.Tensor:
        """Get context-averaged embedding for sequence"""
        sequences = [("protein", sequence)]
        embeddings = self.get_embeddings(sequences, layer=layer)
        
        if method == 'mean':
            context_emb = embeddings[0].mean(dim=0)
        elif method == 'max':
            context_emb = embeddings[0].max(dim=0)[0]
        elif method == 'sum':
            context_emb = embeddings[0].sum(dim=0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        return context_emb


class RGCNESMPredictor(nn.Module):
    """Combined RGCN + ESM-2 model for DDG prediction"""
    
    def __init__(self,
                 node_feat_dim: int = 12,
                 hidden_dim: int = 256,
                 graph_dim: int = 128,
                 num_layers: int = 4,
                 num_edge_types: int = 6,
                 num_node_types: int = 3,
                 num_bases: int = 4,
                 dropout: float = 0.1,
                 pooling: str = 'mean',
                 esm_dim: int = 1280,
                 mlp_hidden_dims: List[int] = [512, 256, 64]):
        super().__init__()
        
        self.graph_dim = graph_dim
        self.esm_dim = esm_dim
        
        # RGCN encoder
        self.rgcn = RGCNDDGPredictor(
            node_feat_dim=node_feat_dim,
            hidden_dim=hidden_dim,
            graph_dim=graph_dim,
            num_layers=num_layers,
            num_edge_types=num_edge_types,
            num_node_types=num_node_types,
            num_bases=num_bases,
            mlp_hidden_dims=[128],
            dropout=dropout,
            pooling=pooling,
            use_dimensional_features=False
        )
        
        # Combined MLP
        combined_dim = graph_dim + esm_dim
        layers = []
        prev_dim = combined_dim
        
        for hidden_dim in mlp_hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self.combined_mlp = nn.Sequential(*layers)
    
    def forward(self, batch_data, esm_embeddings):
        """Forward pass"""
        graph_emb = self.rgcn.get_graph_embeddings(batch_data)
        esm_embeddings = esm_embeddings.to(graph_emb.device)
        combined_emb = torch.cat([graph_emb, esm_embeddings], dim=-1)
        ddg_pred = self.combined_mlp(combined_emb).squeeze(-1)
        return ddg_pred


class TestDataset(torch.utils.data.Dataset):
    """Dataset for test samples"""
    
    def __init__(self, graphs, ddg_values, esm_embeddings, indices):
        self.graphs = graphs
        self.ddg_values = ddg_values
        self.esm_embeddings = esm_embeddings
        self.indices = indices
        
        assert len(graphs) == len(ddg_values) == len(esm_embeddings) == len(indices)
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        return {
            'graph': self.graphs[idx],
            'ddg': float(self.ddg_values[idx]),
            'esm_embedding': self.esm_embeddings[idx],
            'test_idx': self.indices[idx]
        }


def custom_collate_fn(batch):
    """Custom collate function"""
    graphs = [item['graph'] for item in batch]
    ddg_values = [item['ddg'] for item in batch]
    esm_embeddings = [item['esm_embedding'] for item in batch]
    test_indices = [item['test_idx'] for item in batch]
    
    batched_graphs = Batch.from_data_list(graphs)
    ddg_tensor = torch.tensor(ddg_values, dtype=torch.float32)
    esm_tensor = torch.stack(esm_embeddings)
    
    return {
        'graph': batched_graphs,
        'ddg': ddg_tensor,
        'esm_embedding': esm_tensor,
        'test_idx': test_indices
    }


def prepare_test_esm_embeddings(test_df, seq_extractor, esm_generator, 
                                context_window_size=200, cache_file='test_esm_embeddings_cache.pt'):
    """Prepare ESM-2 embeddings for test samples"""
    cache_path = Path(cache_file)
    
    if cache_path.exists():
        print(f"📂 Loading test ESM embeddings from cache: {cache_path}")
        cache_data = torch.load(cache_path)
        return cache_data['embeddings'], cache_data['valid_indices']
    
    print(f"🧬 Generating ESM-2 embeddings for {len(test_df)} test samples...")
    
    embeddings = []
    valid_indices = []
    
    stats = {
        'pdb_not_found': 0,
        'chain_not_found': 0,
        'parse_error': 0,
        'position_out_of_range': 0,
        'wild_type_mismatch': 0,
        'embedding_error': 0,
        'success': 0
    }
    
    failed_cases = []
    
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Processing"):
        pdb_id = row['PDB_ID']
        chain_id = row['chain']
        mutation = row['mutation']
        
        sequence, residue_map = seq_extractor.extract_chain_sequence(pdb_id, chain_id)
        if sequence is None:
            stats['pdb_not_found'] += 1
            failed_cases.append((idx, pdb_id, chain_id, mutation, 'PDB/chain not found'))
            continue
        
        try:
            wild_type, pdb_position, mutant = seq_extractor.parse_mutation(mutation)
        except Exception as e:
            stats['parse_error'] += 1
            failed_cases.append((idx, pdb_id, chain_id, mutation, f'Parse error: {e}'))
            continue
        
        if pdb_position not in residue_map:
            seq_position = pdb_position
            if seq_position < 1 or seq_position > len(sequence):
                stats['position_out_of_range'] += 1
                failed_cases.append((idx, pdb_id, chain_id, mutation, 
                                   f'Position {pdb_position} not in residue map'))
                continue
        else:
            seq_position = residue_map[pdb_position] + 1
        
        if seq_position < 1 or seq_position > len(sequence):
            stats['position_out_of_range'] += 1
            failed_cases.append((idx, pdb_id, chain_id, mutation, 
                               f'Position {seq_position} out of range'))
            continue
        
        actual_aa = sequence[seq_position - 1]
        if actual_aa != wild_type:
            stats['wild_type_mismatch'] += 1
            failed_cases.append((idx, pdb_id, chain_id, mutation, 
                               f'WT mismatch: expected {wild_type}, found {actual_aa}'))
            continue
        
        context_seq, mut_pos_in_context = seq_extractor.get_context_window(
            sequence, seq_position, window_size=context_window_size
        )
        
        try:
            context_emb = esm_generator.get_context_embedding(
                context_seq, method='mean', layer=33
            )
            embeddings.append(context_emb.cpu())
            valid_indices.append(idx)
            stats['success'] += 1
        except Exception as e:
            stats['embedding_error'] += 1
            failed_cases.append((idx, pdb_id, chain_id, mutation, f'Embedding error: {e}'))
            continue
    
    print(f"\n✅ Generated {len(embeddings)} test ESM embeddings")
    print(f"   Success rate: {len(embeddings)/len(test_df)*100:.1f}%")
    
    print(f"\n📊 Processing Statistics:")
    print(f"   ✅ Success: {stats['success']} ({stats['success']/len(test_df)*100:.1f}%)")
    print(f"   ❌ PDB/Chain not found: {stats['pdb_not_found']}")
    print(f"   ❌ Parse errors: {stats['parse_error']}")
    print(f"   ❌ Position out of range: {stats['position_out_of_range']}")
    print(f"   ❌ Wild type mismatch: {stats['wild_type_mismatch']}")
    print(f"   ❌ Embedding errors: {stats['embedding_error']}")
    
    if failed_cases:
        failed_df = pd.DataFrame(failed_cases, 
                                columns=['index', 'PDB_ID', 'chain', 'mutation', 'reason'])
        failed_csv = cache_path.parent / 'failed_test_esm_embeddings.csv'
        failed_df.to_csv(failed_csv, index=False)
        print(f"\n📝 Failed cases saved to: {failed_csv}")
    
    cache_data = {
        'embeddings': embeddings,
        'valid_indices': valid_indices,
        'stats': stats
    }
    torch.save(cache_data, cache_path)
    print(f"\n💾 Saved test embeddings to cache: {cache_path}")
    
    return embeddings, valid_indices


def load_cv_models(cv_dir, device):
    """Load all trained models from CV experiment"""
    cv_path = Path(cv_dir)
    
    if not cv_path.exists():
        raise ValueError(f"CV directory not found: {cv_dir}")
    
    print(f"📂 Searching for models in: {cv_path}")
    print(f"   Directory contents: {[d.name for d in cv_path.iterdir()]}")
    
    models = []
    configs = []
    
    # Strategy 1: Look for fold_X directories (original CV structure)
    fold_dirs = sorted([d for d in cv_path.iterdir() if d.is_dir() and d.name.startswith('fold_')])
    
    if fold_dirs:
        print(f"✅ Found {len(fold_dirs)} fold directories")
        
        for fold_dir in fold_dirs:
            model_path = fold_dir / 'best_model.pt'
            
            if not model_path.exists():
                print(f"⚠️  Model not found in {fold_dir.name}, skipping...")
                continue
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=device)
            config = checkpoint['config']
            
            # Create model
            model = RGCNESMPredictor(**config)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            model.eval()
            
            models.append(model)
            configs.append(config)
            
            print(f"   ✅ Loaded {fold_dir.name}")
    
    # Strategy 2: Look for .pt files directly in the directory
    else:
        print("⚠️  No fold directories found, looking for .pt files directly...")
        model_files = sorted(list(cv_path.glob('*.pt')))
        
        if not model_files:
            raise ValueError(f"No model files (.pt) found in {cv_dir}")
        
        print(f"✅ Found {len(model_files)} .pt files: {[f.name for f in model_files]}")
        
        for model_path in model_files:
            try:
                # Load checkpoint
                checkpoint = torch.load(model_path, map_location=device)
                
                # Check if it has the required keys
                if 'model_state_dict' not in checkpoint or 'config' not in checkpoint:
                    print(f"⚠️  {model_path.name} doesn't have required keys, skipping...")
                    continue
                
                config = checkpoint['config']
                
                # Create model
                model = RGCNESMPredictor(**config)
                model.load_state_dict(checkpoint['model_state_dict'])
                model = model.to(device)
                model.eval()
                
                models.append(model)
                configs.append(config)
                
                print(f"   ✅ Loaded {model_path.name}")
            
            except Exception as e:
                print(f"⚠️  Error loading {model_path.name}: {e}")
                continue
    
    if len(models) == 0:
        raise ValueError(f"No valid models loaded from {cv_dir}")
    
    print(f"\n✅ Successfully loaded {len(models)} model(s)")
    
    return models, configs


def make_predictions(models, test_loader, device, ensemble_method='mean'):
    """Make predictions using ensemble of models"""
    all_fold_predictions = []
    all_true_values = None
    all_test_indices = None
    
    print(f"\n🔮 Making predictions with {len(models)} models...")
    print(f"   Ensemble method: {ensemble_method}")
    
    for fold_idx, model in enumerate(models):
        model.eval()
        fold_preds = []
        fold_true = []
        fold_indices = []
        
        with torch.no_grad():
            for batch in test_loader:
                batch_data = batch['graph'].to(device)
                ddg_true = batch['ddg']
                esm_emb = batch['esm_embedding'].to(device)
                test_idx = batch['test_idx']
                
                ddg_pred = model(batch_data, esm_emb)
                
                fold_preds.extend(ddg_pred.cpu().numpy())
                fold_true.extend(ddg_true.numpy())
                fold_indices.extend(test_idx)
        
        all_fold_predictions.append(np.array(fold_preds))
        
        if all_true_values is None:
            all_true_values = np.array(fold_true)
            all_test_indices = fold_indices
        
        print(f"   ✅ Model {fold_idx + 1}/{len(models)} complete")
    
    # Ensemble predictions
    all_fold_predictions = np.array(all_fold_predictions)  # [n_models, n_samples]
    
    if ensemble_method == 'mean':
        ensemble_preds = np.mean(all_fold_predictions, axis=0)
    elif ensemble_method == 'median':
        ensemble_preds = np.median(all_fold_predictions, axis=0)
    else:
        raise ValueError(f"Unknown ensemble method: {ensemble_method}")
    
    # Calculate prediction uncertainty (std across models)
    pred_uncertainty = np.std(all_fold_predictions, axis=0)
    
    return ensemble_preds, all_true_values, all_test_indices, all_fold_predictions, pred_uncertainty


def evaluate_predictions(true_values, predictions):
    """Calculate evaluation metrics"""
    rmse = np.sqrt(mean_squared_error(true_values, predictions))
    mae = mean_absolute_error(true_values, predictions)
    pcc, p_value = pearsonr(true_values, predictions)
    
    metrics = {
        'PCC': float(pcc),
        'RMSE': float(rmse),
        'MAE': float(mae),
        'PCC_pvalue': float(p_value)
    }
    
    return metrics


def create_visualizations(test_df, true_values, predictions, pred_uncertainty, 
                         metrics, save_dir):
    """Create comprehensive visualizations"""
    save_dir = Path(save_dir)
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Scatter plot: Predicted vs True
    ax1 = fig.add_subplot(gs[0, :2])
    scatter = ax1.scatter(true_values, predictions, 
                         c=pred_uncertainty, cmap='viridis',
                         alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    min_val = min(true_values.min(), predictions.min())
    max_val = max(true_values.max(), predictions.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect')
    
    textstr = f'PCC = {metrics["PCC"]:.4f}\nRMSE = {metrics["RMSE"]:.4f}\nMAE = {metrics["MAE"]:.4f}'
    ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    ax1.set_xlabel('True ΔΔG (kcal/mol)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Predicted ΔΔG (kcal/mol)', fontsize=12, fontweight='bold')
    ax1.set_title('Test Set Predictions: RGCN + ESM-2', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal', adjustable='box')
    
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label('Prediction Uncertainty (Std)', fontsize=10)
    
    # 2. Residual plot
    ax2 = fig.add_subplot(gs[0, 2])
    residuals = predictions - true_values
    ax2.scatter(predictions, residuals, alpha=0.6, s=40, edgecolors='black', linewidth=0.5)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted ΔΔG', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Residuals', fontsize=11, fontweight='bold')
    ax2.set_title('Residual Plot', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. Error distribution
    ax3 = fig.add_subplot(gs[1, 0])
    abs_errors = np.abs(residuals)
    ax3.hist(abs_errors, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    ax3.axvline(metrics['MAE'], color='r', linestyle='--', lw=2, label=f"MAE: {metrics['MAE']:.3f}")
    ax3.set_xlabel('Absolute Error (kcal/mol)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax3.set_title('Error Distribution', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Uncertainty vs Error
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(pred_uncertainty, abs_errors, alpha=0.6, s=40, edgecolors='black', linewidth=0.5)
    ax4.set_xlabel('Prediction Uncertainty (Std)', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Absolute Error', fontsize=11, fontweight='bold')
    ax4.set_title('Uncertainty vs Error', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Prediction uncertainty distribution
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.hist(pred_uncertainty, bins=30, alpha=0.7, color='coral', edgecolor='black')
    ax5.axvline(pred_uncertainty.mean(), color='r', linestyle='--', lw=2, 
               label=f"Mean: {pred_uncertainty.mean():.3f}")
    ax5.set_xlabel('Prediction Uncertainty', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax5.set_title('Uncertainty Distribution', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Error by prediction range
    ax6 = fig.add_subplot(gs[2, 0])
    pred_bins = pd.cut(predictions, bins=5)
    error_by_bin = pd.DataFrame({'bin': pred_bins, 'error': abs_errors})
    error_by_bin.boxplot(column='error', by='bin', ax=ax6)
    ax6.set_xlabel('Prediction Range', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Absolute Error', fontsize=11, fontweight='bold')
    ax6.set_title('Error by Prediction Range', fontsize=12, fontweight='bold')
    plt.sca(ax6)
    plt.xticks(rotation=45, ha='right')
    
    # 7. Top errors
    ax7 = fig.add_subplot(gs[2, 1:])
    top_n = 15
    top_error_indices = np.argsort(abs_errors)[-top_n:][::-1]
    
    top_errors = abs_errors[top_error_indices]
    top_labels = [f"{test_df.iloc[i]['PDB_ID']}_{test_df.iloc[i]['chain']}_{test_df.iloc[i]['mutation']}" 
                  for i in top_error_indices]
    
    y_pos = np.arange(len(top_labels))
    ax7.barh(y_pos, top_errors, alpha=0.7, color='crimson', edgecolor='black')
    ax7.set_yticks(y_pos)
    ax7.set_yticklabels(top_labels, fontsize=8)
    ax7.set_xlabel('Absolute Error (kcal/mol)', fontsize=11, fontweight='bold')
    ax7.set_title(f'Top {top_n} Prediction Errors', fontsize=12, fontweight='bold')
    ax7.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle(f'Independent Test Set Evaluation - RGCN + ESM-2\n'
                 f'PCC: {metrics["PCC"]:.4f} | RMSE: {metrics["RMSE"]:.4f} | MAE: {metrics["MAE"]:.4f}',
                 fontsize=14, fontweight='bold')
    
    plt.savefig(save_dir / 'test_results.png', dpi=300, bbox_inches='tight')
    print(f"📊 Visualization saved to {save_dir / 'test_results.png'}")
    plt.close()


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Independent Test Set Prediction')
    parser.add_argument('--cv_dir', type=str, required=True,
                       help='Path to CV results directory containing trained models')
    parser.add_argument('--test_graphs', type=str, required=True,
                       help='Path to test graphs file (e.g., test_graphs.pt)')
    parser.add_argument('--test_csv', type=str, required=True,
                       help='Path to test mutation CSV file')
    parser.add_argument('--pdb_dir', type=str, default='PDBs',
                       help='Directory containing PDB files')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for prediction')
    parser.add_argument('--context_window', type=int, default=200,
                       help='ESM context window size')
    parser.add_argument('--save_dir', type=str, default='test_results',
                       help='Directory to save results')
    parser.add_argument('--esm_cache', type=str, default='test_esm_embeddings_cache.pt',
                       help='ESM embeddings cache file')
    parser.add_argument('--ensemble_method', type=str, default='mean',
                       choices=['mean', 'median'],
                       help='Ensemble prediction method')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🧬 INDEPENDENT TEST SET PREDICTION: RGCN + ESM-2")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🎯 Device: {device}\n")
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(args.save_dir) / f"test_predictions_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Results directory: {results_dir}\n")
    
    # 1. Load test graphs
    print("="*80)
    print("STEP 1: Loading Test Graphs")
    print("="*80)
    test_graphs_path = Path(args.test_graphs)
    if not test_graphs_path.exists():
        raise FileNotFoundError(f"Test graphs not found: {args.test_graphs}")
    
    print(f"📂 Loading test graphs from: {test_graphs_path}")
    test_graphs = torch.load(test_graphs_path, map_location='cpu')
    print(f"✅ Loaded {len(test_graphs)} test graphs")
    
    # Extract DDG values from graphs
    test_ddg_values = []
    for graph in test_graphs:
        if hasattr(graph, 'ddg'):
            test_ddg_values.append(graph.ddg)
        elif hasattr(graph, 'y'):
            test_ddg_values.append(graph.y.item())
        else:
            raise ValueError("Test graphs don't have DDG values!")
    
    print(f"✅ Extracted {len(test_ddg_values)} DDG values")
    print(f"   Range: [{min(test_ddg_values):.3f}, {max(test_ddg_values):.3f}] kcal/mol\n")
    
    # 2. Load test mutation data
    print("="*80)
    print("STEP 2: Loading Test Mutation Data")
    print("="*80)
    test_csv_path = Path(args.test_csv)
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {args.test_csv}")
    
    print(f"📂 Loading test mutations from: {test_csv_path}")
    test_df = pd.read_csv(test_csv_path)
    print(f"✅ Loaded {len(test_df)} test mutations")
    print(f"   Columns: {list(test_df.columns)}")
    
    # Verify required columns
    required_cols = ['PDB_ID', 'chain', 'mutation']
    for col in required_cols:
        if col not in test_df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    print(f"   Sample mutations: {test_df['mutation'].head(3).tolist()}\n")
    
    # 3. Initialize sequence extractor and ESM generator
    print("="*80)
    print("STEP 3: Initializing ESM-2 Model")
    print("="*80)
    seq_extractor = SequenceExtractor(pdb_dir=args.pdb_dir)
    esm_generator = ESM2EmbeddingGenerator(device=device)
    print()
    
    # 4. Generate ESM embeddings for test set
    print("="*80)
    print("STEP 4: Generating ESM-2 Embeddings for Test Set")
    print("="*80)
    test_esm_embeddings, valid_indices = prepare_test_esm_embeddings(
        test_df,
        seq_extractor,
        esm_generator,
        context_window_size=args.context_window,
        cache_file=args.esm_cache
    )
    
    # Filter test data to match valid embeddings
    if len(valid_indices) != len(test_graphs):
        print(f"\n⚠️  Filtering test data to {len(valid_indices)} valid samples...")
        test_graphs = [test_graphs[i] for i in valid_indices]
        test_ddg_values = [test_ddg_values[i] for i in valid_indices]
        test_df = test_df.iloc[valid_indices].reset_index(drop=True)
        test_indices = list(range(len(test_graphs)))
        print(f"✅ Filtered to {len(test_graphs)} test samples with valid ESM embeddings")
    else:
        test_indices = list(range(len(test_graphs)))
    
    print()
    
    # 5. Load trained models from CV
    print("="*80)
    print("STEP 5: Loading Trained Models from Cross-Validation")
    print("="*80)
    models, configs = load_cv_models(args.cv_dir, device)
    
    if len(models) == 0:
        raise ValueError("No models loaded! Check CV directory.")
    
    print(f"\n📊 Model Configuration:")
    config = configs[0]  # All models should have same config
    for key, value in config.items():
        print(f"   {key}: {value}")
    print()
    
    # 6. Create test dataset and loader
    print("="*80)
    print("STEP 6: Preparing Test DataLoader")
    print("="*80)
    test_dataset = TestDataset(test_graphs, test_ddg_values, test_esm_embeddings, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                            shuffle=False, collate_fn=custom_collate_fn)
    print(f"✅ Test dataset created: {len(test_dataset)} samples")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Number of batches: {len(test_loader)}\n")
    
    # 7. Make predictions
    print("="*80)
    print("STEP 7: Making Predictions on Test Set")
    print("="*80)
    ensemble_preds, true_values, test_sample_indices, all_fold_preds, pred_uncertainty = make_predictions(
        models, test_loader, device, ensemble_method=args.ensemble_method
    )
    
    print(f"\n✅ Predictions complete!")
    print(f"   Total predictions: {len(ensemble_preds)}")
    print(f"   Ensemble method: {args.ensemble_method}")
    print(f"   Mean uncertainty: {pred_uncertainty.mean():.4f} ± {pred_uncertainty.std():.4f}\n")
    
    # 8. Evaluate predictions
    print("="*80)
    print("STEP 8: Evaluating Test Set Performance")
    print("="*80)
    metrics = evaluate_predictions(true_values, ensemble_preds)
    
    print(f"\n📊 Test Set Performance:")
    print(f"   PCC:  {metrics['PCC']:.4f} (p-value: {metrics['PCC_pvalue']:.2e})")
    print(f"   RMSE: {metrics['RMSE']:.4f} kcal/mol")
    print(f"   MAE:  {metrics['MAE']:.4f} kcal/mol\n")
    
    # 9. Save detailed predictions
    print("="*80)
    print("STEP 9: Saving Results")
    print("="*80)
    
    # Create detailed predictions DataFrame
    predictions_data = {
        'test_index': test_sample_indices,
        'PDB_ID': test_df['PDB_ID'].tolist(),
        'chain': test_df['chain'].tolist(),
        'mutation': test_df['mutation'].tolist(),
        'true_ddg': true_values.tolist(),
        'predicted_ddg': ensemble_preds.tolist(),
        'uncertainty': pred_uncertainty.tolist(),
        'error': (ensemble_preds - true_values).tolist(),
        'abs_error': np.abs(ensemble_preds - true_values).tolist()
    }
    
    # Add individual fold predictions
    for fold_idx in range(len(models)):
        predictions_data[f'fold_{fold_idx+1}_pred'] = all_fold_preds[fold_idx].tolist()
    
    predictions_df = pd.DataFrame(predictions_data)
    
    # Sort by absolute error (descending)
    predictions_df_sorted = predictions_df.sort_values('abs_error', ascending=False)
    
    # Save predictions
    pred_file = results_dir / 'test_predictions.csv'
    predictions_df_sorted.to_csv(pred_file, index=False)
    print(f"✅ Predictions saved to: {pred_file}")
    
    # Save metrics
    metrics_file = results_dir / 'test_metrics.json'
    metrics_report = {
        'test_set_size': len(test_graphs),
        'ensemble_method': args.ensemble_method,
        'num_models': len(models),
        'metrics': metrics,
        'prediction_stats': {
            'mean_prediction': float(ensemble_preds.mean()),
            'std_prediction': float(ensemble_preds.std()),
            'min_prediction': float(ensemble_preds.min()),
            'max_prediction': float(ensemble_preds.max()),
            'mean_uncertainty': float(pred_uncertainty.mean()),
            'std_uncertainty': float(pred_uncertainty.std())
        },
        'error_stats': {
            'mean_abs_error': float(np.abs(ensemble_preds - true_values).mean()),
            'median_abs_error': float(np.median(np.abs(ensemble_preds - true_values))),
            'max_abs_error': float(np.abs(ensemble_preds - true_values).max()),
            'errors_under_1': int(np.sum(np.abs(ensemble_preds - true_values) < 1.0)),
            'errors_under_2': int(np.sum(np.abs(ensemble_preds - true_values) < 2.0))
        }
    }
    
    with open(metrics_file, 'w') as f:
        json.dump(metrics_report, f, indent=2)
    print(f"✅ Metrics saved to: {metrics_file}")
    
    # 10. Create visualizations
    print("\n" + "="*80)
    print("STEP 10: Creating Visualizations")
    print("="*80)
    create_visualizations(test_df, true_values, ensemble_preds, pred_uncertainty, 
                         metrics, results_dir)
    
    # 11. Generate final report
    print("\n" + "="*80)
    print("STEP 11: Generating Final Report")
    print("="*80)
    
    report_path = results_dir / 'test_report.txt'
    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("INDEPENDENT TEST SET PREDICTION REPORT\n")
        f.write("RGCN + ESM-2 Model for DDG Prediction\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Device: {device}\n\n")
        
        f.write("EXPERIMENT SETUP:\n")
        f.write("-"*80 + "\n")
        f.write(f"CV Directory: {args.cv_dir}\n")
        f.write(f"Test Graphs: {args.test_graphs}\n")
        f.write(f"Test CSV: {args.test_csv}\n")
        f.write(f"Test Set Size: {len(test_graphs)} samples\n")
        f.write(f"Number of Models: {len(models)} (ensemble)\n")
        f.write(f"Ensemble Method: {args.ensemble_method}\n")
        f.write(f"Context Window: {args.context_window} residues\n\n")
        
        f.write("MODEL ARCHITECTURE:\n")
        f.write("-"*80 + "\n")
        f.write("1. RGCN Graph Encoder:\n")
        f.write(f"   - Graph embedding: {config['graph_dim']}D\n")
        f.write(f"   - Hidden dim: {config['hidden_dim']}D\n")
        f.write(f"   - Layers: {config['num_layers']}\n")
        f.write(f"   - Edge types: {config['num_edge_types']}\n\n")
        f.write("2. ESM-2 Protein Encoder:\n")
        f.write("   - Model: esm2_t33_650M_UR50D\n")
        f.write(f"   - Context window: {args.context_window} residues\n")
        f.write(f"   - Embedding: {config['esm_dim']}D\n\n")
        f.write("3. Combined Predictor:\n")
        f.write(f"   - Input: {config['graph_dim'] + config['esm_dim']}D\n")
        f.write(f"   - MLP: {config['mlp_hidden_dims']}\n\n")
        
        f.write("TEST SET PERFORMANCE:\n")
        f.write("-"*80 + "\n")
        f.write(f"PCC:  {metrics['PCC']:.4f} (p-value: {metrics['PCC_pvalue']:.2e})\n")
        f.write(f"RMSE: {metrics['RMSE']:.4f} kcal/mol\n")
        f.write(f"MAE:  {metrics['MAE']:.4f} kcal/mol\n\n")
        
        f.write("PREDICTION STATISTICS:\n")
        f.write("-"*80 + "\n")
        f.write(f"Mean Prediction: {ensemble_preds.mean():.4f} ± {ensemble_preds.std():.4f}\n")
        f.write(f"Prediction Range: [{ensemble_preds.min():.4f}, {ensemble_preds.max():.4f}]\n")
        f.write(f"Mean Uncertainty: {pred_uncertainty.mean():.4f} ± {pred_uncertainty.std():.4f}\n\n")
        
        f.write("ERROR ANALYSIS:\n")
        f.write("-"*80 + "\n")
        abs_errors = np.abs(ensemble_preds - true_values)
        f.write(f"Mean Absolute Error: {abs_errors.mean():.4f} kcal/mol\n")
        f.write(f"Median Absolute Error: {np.median(abs_errors):.4f} kcal/mol\n")
        f.write(f"Max Absolute Error: {abs_errors.max():.4f} kcal/mol\n")
        f.write(f"Predictions within 1.0 kcal/mol: {np.sum(abs_errors < 1.0)} ({np.sum(abs_errors < 1.0)/len(abs_errors)*100:.1f}%)\n")
        f.write(f"Predictions within 2.0 kcal/mol: {np.sum(abs_errors < 2.0)} ({np.sum(abs_errors < 2.0)/len(abs_errors)*100:.1f}%)\n\n")
        
        f.write("TOP 10 LARGEST ERRORS:\n")
        f.write("-"*80 + "\n")
        top_errors = predictions_df_sorted.head(10)
        for idx, row in top_errors.iterrows():
            f.write(f"{row['PDB_ID']}_{row['chain']}_{row['mutation']}: ")
            f.write(f"True={row['true_ddg']:.3f}, Pred={row['predicted_ddg']:.3f}, ")
            f.write(f"Error={row['error']:.3f}, Uncertainty={row['uncertainty']:.3f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("OUTPUT FILES:\n")
        f.write("-"*80 + "\n")
        f.write("1. test_predictions.csv - Detailed predictions with uncertainty\n")
        f.write("2. test_metrics.json - Complete performance metrics\n")
        f.write("3. test_results.png - Comprehensive visualizations\n")
        f.write("4. test_report.txt - This report\n")
        f.write("\n" + "="*80 + "\n")
    
    print(f"✅ Report saved to: {report_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("🎉 TEST SET PREDICTION COMPLETE!")
    print("="*80)
    print(f"\n📊 Test Set Performance Summary:")
    print(f"   Sample Size: {len(test_graphs)}")
    print(f"   PCC:  {metrics['PCC']:.4f}")
    print(f"   RMSE: {metrics['RMSE']:.4f} kcal/mol")
    print(f"   MAE:  {metrics['MAE']:.4f} kcal/mol")
    print(f"\n📁 All results saved to: {results_dir}")
    print(f"\n   📄 Predictions: {pred_file.name}")
    print(f"   📊 Visualization: test_results.png")
    print(f"   📝 Report: test_report.txt")
    print(f"   📈 Metrics: test_metrics.json")
    print("\n" + "="*80 + "\n")
    
    return metrics_report, results_dir


if __name__ == "__main__":
    main()