"""
Lightweight 3D Convolutional Neural Network (3D CNN) for Protein-DNA Mutation ΔΔG Prediction.
Configurable input channels, convolution filter channels, pooling, and dropout.
Designed specifically for small structural benchmarks (~976 samples) to prevent overfitting.
"""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    # Allow imports before torch installation finishes
    torch = None
    nn = object

if torch is not None:
    class ProteinDNA3DCNN(nn.Module):
        def __init__(self, in_channels=8, conv_channels=None, fc_hidden=64, dropout=0.3):
            super().__init__()
            if conv_channels is None:
                conv_channels = [32, 64, 128]

            self.in_channels = in_channels
            c1, c2, c3 = conv_channels

            # Block 1: (B, in_channels, 20, 20, 20) -> (B, c1, 10, 10, 10)
            self.conv1 = nn.Conv3d(in_channels, c1, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm3d(c1)
            self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

            # Block 2: (B, c1, 10, 10, 10) -> (B, c2, 5, 5, 5)
            self.conv2 = nn.Conv3d(c1, c2, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm3d(c2)
            self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

            # Block 3: (B, c2, 5, 5, 5) -> (B, c3, 5, 5, 5)
            self.conv3 = nn.Conv3d(c2, c3, kernel_size=3, padding=1, bias=False)
            self.bn3 = nn.BatchNorm3d(c3)

            # Global aggregation: (B, c3, 5, 5, 5) -> (B, c3, 1, 1, 1) -> (B, c3)
            self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

            # Regressor head: (B, c3) -> (B, fc_hidden) -> (B, 1)
            self.fc1 = nn.Linear(c3, fc_hidden)
            self.dropout = nn.Dropout(p=dropout)
            self.fc2 = nn.Linear(fc_hidden, 1)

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

        def forward(self, x):
            # Block 1
            x = self.pool1(F.relu(self.bn1(self.conv1(x))))
            # Block 2
            x = self.pool2(F.relu(self.bn2(self.conv2(x))))
            # Block 3
            x = F.relu(self.bn3(self.conv3(x)))
            # Global pooling
            x = self.global_pool(x)
            x = torch.flatten(x, 1)
            # Fully connected
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            out = self.fc2(x)
            return out.squeeze(-1)
else:
    class ProteinDNA3DCNN:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for ProteinDNA3DCNN. Please ensure torch is installed.")
