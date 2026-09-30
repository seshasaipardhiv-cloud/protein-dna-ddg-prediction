"""
Stage 70 - Script 08: Pretrain Multi-View Foundation Encoder
Trains a self-supervised cross-view masked reconstruction autoencoder:
  - Architecture: LayerNorm -> Linear(611 -> 256) -> SiLU -> Linear(256 -> 128) bottleneck -> Linear(128 -> 611)
  - Trained purely on structural reconstruction (zero target labels)
Outputs:
  results/stage70/stage70_pretrained_foundation.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

class MultiViewAutoencoder(nn.Module):
    def __init__(self, in_dim=611, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.SiLU(),
            nn.Linear(latent_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, in_dim)
        )
        
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z

def main():
    print("=== Stage 70 - Step 08: Pretrain Multi-View Foundation Encoder ===")
    torch.manual_seed(42)
    np.random.seed(42)
    
    unlabeled = np.load("results/stage70/stage70_unlabeled_structures.npz")
    X_norm = unlabeled['X_norm']
    n_dev = int(unlabeled['n_dev'])
    
    t_X = torch.tensor(X_norm, dtype=torch.float32)
    dataset = TensorDataset(t_X)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    model = MultiViewAutoencoder(in_dim=X_norm.shape[1], latent_dim=128)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    model.train()
    for epoch in range(15):
        epoch_loss = 0.0
        for (batch_x,) in loader:
            # Masked reconstruction: 20% random feature masking
            mask = torch.rand_like(batch_x) > 0.20
            corrupted_x = batch_x * mask.float()
            
            recon, z = model(corrupted_x)
            loss = criterion(recon, batch_x)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_x)
            
        epoch_loss /= len(X_norm)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:2d} | Pretraining Reconstruction Loss: {epoch_loss:.5f}")
            
    # Extract learned latent representations
    model.eval()
    with torch.no_grad():
        _, Z_all = model(t_X)
        Z_all = Z_all.numpy()
        
    Z_dev = Z_all[:n_dev]
    Z_bm  = Z_all[n_dev:]
    
    out_file = "results/stage70/stage70_pretrained_foundation.npz"
    np.savez_compressed(
        out_file,
        Z_dev=Z_dev.astype(np.float32),
        Z_bm=Z_bm.astype(np.float32),
        latent_dim=128
    )
    print(f"  Pretraining complete. Latent representation: {Z_dev.shape} (dev), {Z_bm.shape} (bm)")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
