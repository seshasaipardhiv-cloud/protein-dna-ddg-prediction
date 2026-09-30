"""
Multimodal Fusion Network: 3D CNN (Local Voxel Difference) + 29 Engineered Biophysical Features.
Combines deep volumetric spatial representations with global interface, SASA, and network metrics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ProteinDNAFusionModel(nn.Module):
    def __init__(self, in_channels=8, embedding_dim=128, num_tabular_features=29,
                 tab_hidden=32, fusion_hidden=64, dropout=0.2):
        super().__init__()
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.num_tabular_features = num_tabular_features

        # 1. 3D CNN Volumetric Feature Extractor
        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(32)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(64)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm3d(128)

        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # CNN embedding projection
        self.cnn_fc = nn.Linear(128, embedding_dim)
        self.cnn_dropout = nn.Dropout(p=dropout)

        # 2. Tabular Biophysical Feature Projector (29 features)
        self.tab_fc = nn.Linear(num_tabular_features, tab_hidden)
        self.tab_ln = nn.LayerNorm(tab_hidden)
        self.tab_dropout = nn.Dropout(p=dropout)

        # 3. Multimodal Fusion Head
        fused_dim = embedding_dim + tab_hidden
        self.fusion_fc1 = nn.Linear(fused_dim, fusion_hidden)
        self.fusion_dropout = nn.Dropout(p=dropout)
        self.fusion_fc2 = nn.Linear(fusion_hidden, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x_voxel, x_tab):
        # 3D CNN branch
        x_vox = self.pool1(F.relu(self.bn1(self.conv1(x_voxel))))
        x_vox = self.pool2(F.relu(self.bn2(self.conv2(x_vox))))
        x_vox = F.relu(self.bn3(self.conv3(x_vox)))
        x_vox = self.global_pool(x_vox)
        x_vox = torch.flatten(x_vox, 1)
        e_cnn = self.cnn_dropout(F.relu(self.cnn_fc(x_vox)))

        # Tabular branch
        e_tab = self.tab_dropout(F.relu(self.tab_ln(self.tab_fc(x_tab))))

        # Concatenation and regression
        fused = torch.cat([e_cnn, e_tab], dim=1)
        h = self.fusion_dropout(F.relu(self.fusion_fc1(fused)))
        out = self.fusion_fc2(h)
        return out.squeeze(-1)
