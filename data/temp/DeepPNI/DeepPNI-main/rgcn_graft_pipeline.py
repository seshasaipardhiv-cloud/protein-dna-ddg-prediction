"""
Relational GCN with Edge-Aware Message Passing
Implementation inspired by GRAFT-Nets with edge features participating in message passing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.data import Data, DataLoader, Batch
from torch_geometric.utils import softmax
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class EdgeAwareRGCNConv(MessagePassing):
    """
    Edge-Aware Relational GCN Layer
    
    Similar to GRAFT-Nets, edges participate in message passing with learnable weights.
    Each edge type has its own transformation matrix and edge weights are randomly initialized.
    """
    
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 num_edge_types: int,
                 num_bases: Optional[int] = None,
                 num_blocks: Optional[int] = None,
                 aggr: str = 'mean',
                 root_weight: bool = True,
                 bias: bool = True,
                 edge_dim: int = 16):
        """
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            num_edge_types: Number of edge relation types
            num_bases: Number of bases for basis-decomposition (if None, use standard)
            num_blocks: Number of blocks for block-diagonal decomposition
            aggr: Aggregation scheme ('mean', 'add', 'max')
            root_weight: Whether to add a root node transformation
            bias: Whether to add bias
            edge_dim: Edge embedding dimension
        """
        super().__init__(aggr=aggr, node_dim=0)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_edge_types = num_edge_types
        self.num_bases = num_bases
        self.num_blocks = num_blocks
        self.edge_dim = edge_dim
        
        # Edge type embeddings - randomly initialized like GRAFT-Nets
        self.edge_type_emb = nn.Embedding(num_edge_types, edge_dim)
        nn.init.xavier_uniform_(self.edge_type_emb.weight)
        
        # Edge weight transformation
        self.edge_weight_nn = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.ReLU(),
            nn.Linear(edge_dim, 1),
            nn.Sigmoid()  # Edge weights in [0, 1]
        )
        
        # Relation-specific transformations
        if num_bases is not None:
            # Basis-decomposition for parameter efficiency
            self.weight = nn.Parameter(torch.Tensor(num_bases, in_channels, out_channels))
            self.comp = nn.Parameter(torch.Tensor(num_edge_types, num_bases))
        elif num_blocks is not None:
            # Block-diagonal decomposition
            assert in_channels % num_blocks == 0 and out_channels % num_blocks == 0
            self.weight = nn.Parameter(
                torch.Tensor(num_edge_types, num_blocks, 
                           in_channels // num_blocks, out_channels // num_blocks)
            )
        else:
            # Standard: separate weight matrix for each edge type
            self.weight = nn.Parameter(torch.Tensor(num_edge_types, in_channels, out_channels))
        
        # Root transformation (self-loop)
        if root_weight:
            self.root = nn.Parameter(torch.Tensor(in_channels, out_channels))
        else:
            self.register_parameter('root', None)
        
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters"""
        # Xavier initialization for weight matrices
        nn.init.xavier_uniform_(self.weight)
        
        if self.root is not None:
            nn.init.xavier_uniform_(self.root)
        
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        
        if hasattr(self, 'comp'):
            nn.init.xavier_uniform_(self.comp)
    
    def forward(self, x, edge_index, edge_type):
        """
        Forward pass with edge-aware message passing
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]
            edge_type: Edge types [E]
            
        Returns:
            Updated node features [N, out_channels]
        """
        # Compute relation-specific weight matrices
        if self.num_bases is not None:
            # Basis-decomposition: W_r = sum_b(a_rb * V_b)
            weight = torch.einsum('rb,bio->rio', self.comp, self.weight)
        elif self.num_blocks is not None:
            # Block-diagonal
            weight = self.weight.flatten(1)
            weight = weight.view(self.num_edge_types, self.in_channels, self.out_channels)
        else:
            weight = self.weight
        
        # Get edge embeddings and compute edge weights
        edge_emb = self.edge_type_emb(edge_type)  # [E, edge_dim]
        edge_weights = self.edge_weight_nn(edge_emb).squeeze(-1)  # [E]
        
        # Propagate messages
        out = self.propagate(edge_index, x=x, edge_type=edge_type, 
                           weight=weight, edge_weights=edge_weights)
        
        # Root transformation (self-loop)
        if self.root is not None:
            out = out + x @ self.root
        
        # Add bias
        if self.bias is not None:
            out = out + self.bias
        
        return out
    
    def message(self, x_j, edge_type, weight, edge_weights):
        """
        Construct messages
        
        Args:
            x_j: Source node features [E, in_channels]
            edge_type: Edge types [E]
            weight: Weight matrices [num_edge_types, in_channels, out_channels]
            edge_weights: Learned edge weights [E]
            
        Returns:
            Messages [E, out_channels]
        """
        # Transform source features based on edge type
        # For each edge, select the appropriate weight matrix
        out = torch.zeros(x_j.size(0), weight.size(-1), device=x_j.device)
        
        for i in range(self.num_edge_types):
            mask = edge_type == i
            if mask.any():
                # Transform features for edges of this type
                transformed = x_j[mask] @ weight[i]
                # Apply learned edge weights
                out[mask] = transformed * edge_weights[mask].unsqueeze(-1)
        
        return out
    
    def __repr__(self):
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, num_edge_types={self.num_edge_types})')


class EdgeAwareRGCN(nn.Module):
    """
    Multi-layer Edge-Aware RGCN
    """
    
    def __init__(self,
                 node_feat_dim: int,
                 hidden_dim: int,
                 num_layers: int,
                 num_edge_types: int,
                 num_node_types: int = 3,
                 num_bases: Optional[int] = None,
                 dropout: float = 0.1,
                 use_node_embeddings: bool = True):
        """
        Args:
            node_feat_dim: Input node feature dimension
            hidden_dim: Hidden dimension
            num_layers: Number of RGCN layers
            num_edge_types: Number of edge types
            num_node_types: Number of node types
            num_bases: Number of bases for basis-decomposition (reduces parameters)
            dropout: Dropout rate
            use_node_embeddings: Whether to use learnable node type embeddings
        """
        super().__init__()
        
        self.node_feat_dim = node_feat_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_edge_types = num_edge_types
        self.dropout = dropout
        self.use_node_embeddings = use_node_embeddings
        
        # Node type embeddings
        if use_node_embeddings:
            self.node_type_emb = nn.Embedding(num_node_types, 1) #hidden_dim // 4
            input_dim = node_feat_dim + 1 #hidden_dim // 4
        else:
            input_dim = node_feat_dim
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # RGCN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            conv = EdgeAwareRGCNConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                num_edge_types=num_edge_types,
                num_bases=num_bases,
                aggr='mean',
                root_weight=True
            )
            self.convs.append(conv)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        print(f"✅ Created {num_layers}-layer Edge-Aware RGCN")
        print(f"   - Node feature dim: {node_feat_dim}")
        print(f"   - Hidden dim: {hidden_dim}")
        print(f"   - Edge types: {num_edge_types}")
        print(f"   - Basis decomposition: {num_bases if num_bases else 'None (full params)'}")
    
    def forward(self, x, edge_index, edge_type, node_type=None, batch=None):
        """
        Forward pass
        
        Args:
            x: Node features [N, node_feat_dim]
            edge_index: Edge indices [2, E]
            edge_type: Edge types [E]
            node_type: Node types [N] (optional)
            batch: Batch vector [N] (optional)
            
        Returns:
            Node embeddings [N, hidden_dim]
        """
        # Add node type embeddings
        if self.use_node_embeddings and node_type is not None:
            node_emb = self.node_type_emb(node_type)
            x = torch.cat([x, node_emb], dim=-1)
        
        # Input projection
        x = self.input_proj(x)
        
        # RGCN layers with residual connections
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x_residual = x
            
            # RGCN convolution with edge-aware message passing
            x = conv(x, edge_index, edge_type)
            
            # Batch normalization
            x = bn(x)
            
            # Activation
            x = F.relu(x)
            
            # Dropout
            x = F.dropout(x, p=self.dropout, training=self.training)
            
            # Residual connection
            x = x + x_residual
        
        return x


class GraphEmbeddingLayer(nn.Module):
    """
    Graph-level embedding from node embeddings
    """
    
    def __init__(self, 
                 node_dim: int,
                 graph_dim: int,
                 pooling: str = 'attention'):
        """
        Args:
            node_dim: Node embedding dimension
            graph_dim: Output graph embedding dimension
            pooling: Pooling method ('mean', 'max', 'add', 'attention')
        """
        super().__init__()
        
        self.pooling = pooling
        
        if pooling == 'mean': #attention
            # Attention-based pooling
            self.att_nn = nn.Sequential(
                nn.Linear(node_dim, node_dim),
                nn.Tanh(),
                nn.Linear(node_dim, 1)
            )
        
        # Final projection
        self.output_proj = nn.Sequential(
            nn.Linear(node_dim, graph_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    
    def forward(self, x, batch=None):
        """
        Args:
            x: Node embeddings [N, node_dim]
            batch: Batch vector [N]
            
        Returns:
            Graph embeddings [batch_size, graph_dim]
        """
        if self.pooling == 'attention': #attention
            # Attention scores
            att_scores = self.att_nn(x)  # [N, 1]
            
            if batch is not None:
                att_scores = softmax(att_scores, batch, dim=0)
                # Weighted sum
                graph_emb = global_add_pool(x * att_scores, batch)
            else:
                att_scores = F.softmax(att_scores, dim=0)
                graph_emb = (x * att_scores).sum(dim=0, keepdim=True)
        
        elif self.pooling == 'mean':
            graph_emb = global_mean_pool(x, batch) if batch is not None else x.mean(dim=0, keepdim=True)
        
        elif self.pooling == 'max':
            graph_emb = global_max_pool(x, batch) if batch is not None else x.max(dim=0, keepdim=True)[0]
        
        elif self.pooling == 'add':
            graph_emb = global_add_pool(x, batch) if batch is not None else x.sum(dim=0, keepdim=True)
        
        # Project to final dimension
        graph_emb = self.output_proj(graph_emb)
        
        return graph_emb


class DDGPredictionHead(nn.Module):
    """
    MLP head for DDG prediction
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int] = [256, 128, 64],
                 dropout: float = 0.3):
        """
        Args:
            input_dim: Input dimension
            hidden_dims: Hidden layer dimensions
            dropout: Dropout rate
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: Input features [batch_size, input_dim]
            
        Returns:
            DDG predictions [batch_size]
        """
        return self.mlp(x).squeeze(-1)


class RGCNDDGPredictor(nn.Module):
    """
    Complete RGCN model for DDG prediction
    """
    
    def __init__(self,
                 node_feat_dim: int = 12,
                 hidden_dim: int = 256,
                 graph_dim: int = 128,
                 num_layers: int = 4,
                 num_edge_types: int = 6,
                 num_node_types: int = 3,
                 num_bases: Optional[int] = 4,
                 mlp_hidden_dims: List[int] = [256, 128, 64],
                 dropout: float = 0.1,
                 pooling: str = 'mean',
                 use_dimensional_features: bool = False,
                 dimensional_feat_dim: int = 0):
        """
        Args:
            node_feat_dim: Input node feature dimension
            hidden_dim: Hidden dimension for RGCN
            graph_dim: Graph embedding dimension
            num_layers: Number of RGCN layers
            num_edge_types: Number of edge types (should be 6)
            num_node_types: Number of node types (should be 3)
            num_bases: Number of bases for basis-decomposition
            mlp_hidden_dims: Hidden dimensions for prediction MLP
            dropout: Dropout rate
            pooling: Graph pooling method
            use_dimensional_features: Whether to use additional dimensional features
            dimensional_feat_dim: Dimension of dimensional features
        """
        super().__init__()
        
        self.use_dimensional_features = use_dimensional_features
        
        # Edge-Aware RGCN encoder
        self.rgcn = EdgeAwareRGCN(
            node_feat_dim=node_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_edge_types=num_edge_types,
            num_node_types=num_node_types,
            num_bases=num_bases,
            dropout=dropout
        )
        
        # Graph embedding layer
        self.graph_embedding = GraphEmbeddingLayer(
            node_dim=hidden_dim,
            graph_dim=graph_dim,
            pooling=pooling
        )
        
        # DDG prediction head
        mlp_input_dim = graph_dim
        if use_dimensional_features:
            mlp_input_dim += dimensional_feat_dim
        
        self.ddg_predictor = DDGPredictionHead(
            input_dim=mlp_input_dim,
            hidden_dims=mlp_hidden_dims,
            dropout=dropout
        )
        
        print(f"\n🧬 RGCN DDG Predictor Created:")
        print(f"   - Graph embedding dim: {graph_dim}")
        print(f"   - MLP input dim: {mlp_input_dim}")
        print(f"   - Pooling: {pooling}")
    
    def forward(self, batch_data, dimensional_features=None):
        """
        Forward pass
        
        Args:
            batch_data: Batched graph data
            dimensional_features: Optional dimensional features [batch_size, dim]
            
        Returns:
            DDG predictions [batch_size]
        """
        # Node embeddings via RGCN
        node_emb = self.rgcn(
            x=batch_data.x,
            edge_index=batch_data.edge_index,
            edge_type=batch_data.edge_type,
            node_type=batch_data.node_type,
            batch=batch_data.batch
        )
        
        # Graph embeddings
        graph_emb = self.graph_embedding(node_emb, batch_data.batch)
        
        # Concatenate with dimensional features if provided
        if self.use_dimensional_features and dimensional_features is not None:
            graph_emb = torch.cat([graph_emb, dimensional_features], dim=-1)
        
        # Predict DDG
        ddg_pred = self.ddg_predictor(graph_emb)
        
        return ddg_pred
    
    def get_graph_embeddings(self, batch_data):
        """
        Extract graph embeddings without prediction
        
        Args:
            batch_data: Batched graph data
            
        Returns:
            Graph embeddings [batch_size, graph_dim]
        """
        with torch.no_grad():
            node_emb = self.rgcn(
                x=batch_data.x,
                edge_index=batch_data.edge_index,
                edge_type=batch_data.edge_type,
                node_type=batch_data.node_type,
                batch=batch_data.batch
            )
            
            graph_emb = self.graph_embedding(node_emb, batch_data.batch)
        
        return graph_emb


# Quick test
if __name__ == "__main__":
    print("🧪 Testing Edge-Aware RGCN...")
    print("="*60)
    
    # Create dummy data
    num_nodes = 50
    num_edges = 100
    node_feat_dim = 12
    num_edge_types = 6
    
    x = torch.randn(num_nodes, node_feat_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_type = torch.randint(0, num_edge_types, (num_edges,))
    node_type = torch.randint(0, 3, (num_nodes,))
    
    print(f"Test data:")
    print(f"  Nodes: {num_nodes}, Features: {node_feat_dim}")
    print(f"  Edges: {num_edges}, Edge types: {num_edge_types}")
    
    # Create model
    model = RGCNDDGPredictor(
        node_feat_dim=node_feat_dim,
        hidden_dim=256,
        graph_dim=128,
        num_layers=4,
        num_edge_types=num_edge_types,
        num_node_types=3,
        num_bases=4,
        pooling='mean'
    )
    
    # Create batch
    batch_data = Data(x=x, edge_index=edge_index, edge_type=edge_type, node_type=node_type)
    batch_data.batch = torch.zeros(num_nodes, dtype=torch.long)
    
    # Forward pass
    output = model(batch_data)
    
    print(f"\n✅ Model output shape: {output.shape}")
    print(f"✅ Expected: [1] (single graph, single prediction)")
    print(f"✅ Prediction value: {output.item():.4f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    print(f"\n🎉 Test successful! Model is ready for training.")
