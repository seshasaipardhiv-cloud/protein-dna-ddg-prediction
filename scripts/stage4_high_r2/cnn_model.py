"""
Stage 4 - Step 3: 3D CNN Model Architectures
=============================================
Defines five lightweight, CPU-efficient 3D CNN architectures for 3D mutation geometry:
  - CNN-A: 3-layer 3D ResNet (baseline, ~200K params)
  - CNN-B: 5-layer 3D ResNet (deeper, ~500K params)
  - CNN-C: 3D DenseNet with dense residual connections (~300K params)
  - CNN-D: Multi-scale 3D CNN with parallel receptive fields (3^3, 5^3) (~400K params)
  - CNN-E: 3D ResNet with Squeeze-and-Excitation (SE) channel attention (~520K params)

Inputs:
  (B, 80, G, G, G) where 80 = 20 WT + 20 MUT + 20 DELTA + 20 ABS_DELTA
Outputs:
  embedding: (B, 128)
  ddg_pred: (B,)
"""

import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Data Augmentation: 24 Discrete SO(3) Cubic Rotations via rot90 & flips
# -----------------------------------------------------------------------------
# 24 combinations of axis permutations and flips that preserve the cube orientation
CUBIC_TRANSFORMS = [
    # (dim1, dim2, k_rot90, flip_dims)
    (2, 3, 0, ()),
    (2, 3, 1, ()),
    (2, 3, 2, ()),
    (2, 3, 3, ()),
    (3, 4, 1, ()),
    (3, 4, 2, ()),
    (3, 4, 3, ()),
    (2, 4, 1, ()),
    (2, 4, 2, ()),
    (2, 4, 3, ()),
    (2, 3, 0, (2, 3)),
    (2, 3, 1, (2, 3)),
    (2, 3, 2, (2, 3)),
    (2, 3, 3, (2, 3)),
    (3, 4, 1, (3, 4)),
    (3, 4, 2, (3, 4)),
    (3, 4, 3, (3, 4)),
    (2, 4, 1, (2, 4)),
    (2, 4, 2, (2, 4)),
    (2, 4, 3, (2, 4)),
    (2, 3, 0, (2, 4)),
    (2, 3, 1, (2, 4)),
    (2, 3, 2, (2, 4)),
    (2, 3, 3, (2, 4))
]

def augment_3d_batch(x, transform_idx=None):
    """
    Applies one of the 24 cubic rotations to tensor (B, C, D, H, W).
    Applied jointly to all channels (WT, MUT, DELTA, ABS_DELTA).
    """
    if transform_idx is None:
        transform_idx = random.randint(0, len(CUBIC_TRANSFORMS) - 1)
    
    d1, d2, k, flips = CUBIC_TRANSFORMS[transform_idx % len(CUBIC_TRANSFORMS)]
    out = x
    if k > 0:
        out = torch.rot90(out, k, [d1, d2])
    if flips:
        out = torch.flip(out, list(flips))
    return out

# -----------------------------------------------------------------------------
# Common Building Blocks
# -----------------------------------------------------------------------------
class ResBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(channels)

    def forward(self, x):
        res = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += res
        return self.relu(out)

class SEBlock3D(nn.Module):
    """Squeeze-and-Excitation channel attention block in 3D."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 8))
        self.fc2 = nn.Linear(max(channels // reduction, 8), channels)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = x.view(b, c, -1).mean(dim=-1)
        y = self.fc2(self.relu(self.fc1(y)))
        scale = self.sigmoid(y).view(b, c, 1, 1, 1)
        return x * scale

# -----------------------------------------------------------------------------
# Architecture A: Baseline 3D ResNet (~200K params)
# -----------------------------------------------------------------------------
class CNNA_ResNet3D(nn.Module):
    def __init__(self, in_channels=80, embed_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True)
        )
        self.stage1 = nn.Sequential(
            ResBlock3D(32),
            nn.MaxPool3d(2)  # 16 -> 8
        )
        self.stage2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            ResBlock3D(64),
            nn.MaxPool3d(2)  # 8 -> 4
        )
        self.stage3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            ResBlock3D(128),
            nn.AdaptiveAvgPool3d(1)  # (B, 128, 1, 1, 1)
        )
        self.fc_embed = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Linear(embed_dim, 1)

    def extract_features(self, x):
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = h.view(h.size(0), -1)
        return self.fc_embed(h)

    def forward(self, x):
        emb = self.extract_features(x)
        return self.head(emb).squeeze(-1)

# -----------------------------------------------------------------------------
# Architecture B: Deeper 5-Layer 3D ResNet (~500K params)
# -----------------------------------------------------------------------------
class CNNB_DeepResNet3D(nn.Module):
    def __init__(self, in_channels=80, embed_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True)
        )
        self.block1 = ResBlock3D(32)
        self.down1 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )
        self.block2 = ResBlock3D(64)
        self.down2 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 8 -> 4
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True)
        )
        self.block3 = ResBlock3D(128)
        self.down3 = nn.Sequential(
            nn.Conv3d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),  # 4 -> 2
            nn.BatchNorm3d(192),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc_embed = nn.Sequential(
            nn.Linear(192, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Linear(embed_dim, 1)

    def extract_features(self, x):
        h = self.stem(x)
        h = self.block1(h)
        h = self.down1(h)
        h = self.block2(h)
        h = self.down2(h)
        h = self.block3(h)
        h = self.down3(h)
        h = self.pool(h).view(h.size(0), -1)
        return self.fc_embed(h)

    def forward(self, x):
        emb = self.extract_features(x)
        return self.head(emb).squeeze(-1)

# -----------------------------------------------------------------------------
# Architecture C: 3D DenseNet with dense skip connections (~300K params)
# -----------------------------------------------------------------------------
class CNNC_DenseNet3D(nn.Module):
    def __init__(self, in_channels=80, embed_dim=128, growth_rate=16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True)
        )
        # Dense Block 1
        self.d1_c1 = nn.Conv3d(32, growth_rate, 3, padding=1, bias=False)
        self.d1_c2 = nn.Conv3d(32 + growth_rate, growth_rate, 3, padding=1, bias=False)
        self.trans1 = nn.Sequential(
            nn.Conv3d(32 + 2*growth_rate, 48, 1, bias=False),
            nn.BatchNorm3d(48),
            nn.ReLU(inplace=True),
            nn.AvgPool3d(2)  # 16 -> 8
        )
        # Dense Block 2
        self.d2_c1 = nn.Conv3d(48, growth_rate, 3, padding=1, bias=False)
        self.d2_c2 = nn.Conv3d(48 + growth_rate, growth_rate, 3, padding=1, bias=False)
        self.trans2 = nn.Sequential(
            nn.Conv3d(48 + 2*growth_rate, 96, 1, bias=False),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc_embed = nn.Sequential(
            nn.Linear(96, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Linear(embed_dim, 1)

    def extract_features(self, x):
        h0 = self.stem(x)
        # Block 1
        x1 = F.relu(self.d1_c1(h0))
        c1 = torch.cat([h0, x1], dim=1)
        x2 = F.relu(self.d1_c2(c1))
        c2 = torch.cat([c1, x2], dim=1)
        t1 = self.trans1(c2)
        # Block 2
        y1 = F.relu(self.d2_c1(t1))
        cy1 = torch.cat([t1, y1], dim=1)
        y2 = F.relu(self.d2_c2(cy1))
        cy2 = torch.cat([cy1, y2], dim=1)
        t2 = self.trans2(cy2).view(x.size(0), -1)
        return self.fc_embed(t2)

    def forward(self, x):
        emb = self.extract_features(x)
        return self.head(emb).squeeze(-1)

# -----------------------------------------------------------------------------
# Architecture D: Multi-scale 3D CNN (Parallel Receptive Fields 3^3, 5^3) (~400K)
# -----------------------------------------------------------------------------
class CNND_MultiScale3D(nn.Module):
    def __init__(self, in_channels=80, embed_dim=128):
        super().__init__()
        # Branch 1: standard 3x3x3
        self.branch3 = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            ResBlock3D(32),
            nn.MaxPool3d(2)
        )
        # Branch 2: broader 5x5x5
        self.branch5 = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            ResBlock3D(32),
            nn.MaxPool3d(2)
        )
        # Combined stage
        self.combined = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            ResBlock3D(128),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc_embed = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Linear(embed_dim, 1)

    def extract_features(self, x):
        h3 = self.branch3(x)
        h5 = self.branch5(x)
        cat = torch.cat([h3, h5], dim=1)
        feat = self.combined(cat).view(x.size(0), -1)
        return self.fc_embed(feat)

    def forward(self, x):
        emb = self.extract_features(x)
        return self.head(emb).squeeze(-1)

# -----------------------------------------------------------------------------
# Architecture E: 3D CNN with Squeeze-and-Excitation Attention (~520K)
# -----------------------------------------------------------------------------
class CNNE_AttentionResNet3D(nn.Module):
    def __init__(self, in_channels=80, embed_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            SEBlock3D(32)
        )
        self.stage1 = nn.Sequential(
            ResBlock3D(32),
            SEBlock3D(32),
            nn.MaxPool3d(2)
        )
        self.stage2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            ResBlock3D(64),
            SEBlock3D(64),
            nn.MaxPool3d(2)
        )
        self.stage3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            ResBlock3D(128),
            SEBlock3D(128),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc_embed = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Linear(embed_dim, 1)

    def extract_features(self, x):
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        feat = h.view(x.size(0), -1)
        return self.fc_embed(feat)

    def forward(self, x):
        emb = self.extract_features(x)
        return self.head(emb).squeeze(-1)

def create_cnn_model(arch_name='CNN-A', in_channels=80, embed_dim=128):
    """Factory method to instantiate one of the five 3D CNN architectures."""
    arch = arch_name.upper().replace('-', '_')
    if arch in ['CNN_A', 'CNNA']:
        return CNNA_ResNet3D(in_channels=in_channels, embed_dim=embed_dim)
    elif arch in ['CNN_B', 'CNNB']:
        return CNNB_DeepResNet3D(in_channels=in_channels, embed_dim=embed_dim)
    elif arch in ['CNN_C', 'CNNC']:
        return CNNC_DenseNet3D(in_channels=in_channels, embed_dim=embed_dim)
    elif arch in ['CNN_D', 'CNND']:
        return CNND_MultiScale3D(in_channels=in_channels, embed_dim=embed_dim)
    elif arch in ['CNN_E', 'CNNE']:
        return CNNE_AttentionResNet3D(in_channels=in_channels, embed_dim=embed_dim)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}. Choose from CNN-A, CNN-B, CNN-C, CNN-D, CNN-E.")

class VoxelDataset(torch.utils.data.Dataset):
    def __init__(self, df, is_train=True, augment=True):
        import os, numpy as np
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.augment = augment and is_train
        self.voxel_paths = self.df['voxel_path'].tolist()
        self.targets = self.df['ddg'].astype(np.float32).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        import os, numpy as np
        vpath = self.voxel_paths[idx]
        y = self.targets[idx]
        if vpath and os.path.exists(vpath):
            data = np.load(vpath)
            wt = data['wt']
            mut = data['mut']
            delta = data['delta']
            abs_delta = data['abs_delta']
            tensor_80 = np.concatenate([wt, mut, delta, abs_delta], axis=0).astype(np.float32)
        else:
            tensor_80 = np.zeros((80, 16, 16, 16), dtype=np.float32)

        x_t = torch.from_numpy(tensor_80)
        if self.augment:
            x_t = augment_3d_batch(x_t.unsqueeze(0)).squeeze(0)

        return x_t, torch.tensor(y, dtype=torch.float32), idx

if __name__ == '__main__':
    print("Testing 3D CNN Architectures on dummy input (B=2, C=80, G=16)...")
    dummy_x = torch.randn(2, 80, 16, 16, 16)
    
    # Test augmentation
    aug_x = augment_3d_batch(dummy_x, transform_idx=3)
    print("Augmentation test shape:", aug_x.shape)
    assert aug_x.shape == dummy_x.shape, "Augmentation shape mismatch"

    models = ['CNN-A', 'CNN-B', 'CNN-C', 'CNN-D', 'CNN-E']
    for name in models:
        m = create_cnn_model(name)
        params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        emb = m.extract_features(dummy_x)
        out = m(dummy_x)
        print(f"{name}: params={params:,}, embed shape={emb.shape}, out shape={out.shape}")
        assert emb.shape == (2, 128)
        assert out.shape == (2,)
    print("All 3D CNN architectures verified successfully!")
