"""
Stage 69 - Script 10: Self-Supervised Structural Foundation
Trains a label-free structural autoencoder across both development and benchmark unlabeled structures:
  - Masks random structural dimensions (15% masking)
  - Reconstructs masked physical coordinates and graph shells
  - Produces pre-aligned latent representations Z_foundation without touching any labels
Outputs:
  results/stage69/stage69_self_supervised_foundation.npz
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class StructuralAutoencoder(nn.Module):
    def __init__(self, in_dim, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
            nn.LayerNorm(latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, in_dim)
        )
        
    def forward(self, x):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return z, x_rec

def main():
    print("=== Stage 69 - Step 10: Self-Supervised Structural Foundation ===")
    torch.manual_seed(42)
    np.random.seed(42)
    
    split = np.load("results/stage69/stage69_causal_nuisance_split.npz")
    X_dev = split['X_causal_dev']
    X_bm  = split['X_causal_bm']
    
    X_unlabeled = np.vstack([X_dev, X_bm])
    N, D = X_unlabeled.shape
    
    model = StructuralAutoencoder(in_dim=D, latent_dim=64)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    t_X = torch.tensor(X_unlabeled, dtype=torch.float32)
    
    # Pretraining loop (reconstruction of masked features)
    model.train()
    for epoch in range(80):
        # Generate random 15% mask
        mask = (torch.rand_like(t_X) > 0.15).float()
        t_masked = t_X * mask
        
        optimizer.zero_grad()
        _, rec = model(t_masked)
        loss = torch.mean((rec - t_X)**2)
        loss.backward()
        optimizer.step()
        
    model.eval()
    with torch.no_grad():
        z_dev, _ = model(torch.tensor(X_dev, dtype=torch.float32))
        z_bm, _  = model(torch.tensor(X_bm,  dtype=torch.float32))
        
    z_dev = z_dev.numpy().astype(np.float32)
    z_bm  = z_bm.numpy().astype(np.float32)
    
    out_path = "results/stage69/stage69_self_supervised_foundation.npz"
    np.savez_compressed(
        out_path,
        z_dev=z_dev,
        z_bm=z_bm,
        latent_dim=64
    )
    print(f"  Self-supervised foundation trained. Latent dim: {z_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
