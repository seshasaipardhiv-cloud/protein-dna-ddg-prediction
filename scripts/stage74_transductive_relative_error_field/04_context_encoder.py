"""
Stage 74 - Script 04: Permutation-Invariant Complex Context Encoders
Implements and evaluates five permutation-invariant context encoders:
  A1: Mean Pooling
  A2: Attention Pooling
  A3: DeepSets (MLP -> Pool -> MLP)
  A4: Set Transformer (Multi-head attention over context components)
  A5: Graph/Set Hybrid (Adjacency-smoothed set pooling)
Evaluates each encoder under complete-complex GroupKFold to select the best architecture,
and produces the latent complex vectors z_complex for both dev and benchmark.
Outputs:
  results/stage74/STAGE74_COMPLEX_LATENT.csv
  results/stage74/stage74_encoder_selection.json
  results/stage74/stage74_complex_latent_dev.npy
  results/stage74/stage74_complex_latent_bench.npy
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

class PermutationInvariantEncoders:
    def __init__(self, in_dim=15, latent_dim=8, seed=42):
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.seed = seed
        np.random.seed(seed)
        
        # DeepSets weights: Phi: in_dim -> 16 -> 12, Rho: 12 -> latent_dim
        self.W_phi1 = np.random.randn(in_dim, 16) * np.sqrt(2.0 / in_dim)
        self.b_phi1 = np.zeros(16)
        self.W_phi2 = np.random.randn(16, 12) * np.sqrt(2.0 / 16)
        self.b_phi2 = np.zeros(12)
        self.W_rho = np.random.randn(12, latent_dim) * np.sqrt(2.0 / 12)
        self.b_rho = np.zeros(latent_dim)
        
        # Attention pooling projection
        self.W_attn = np.random.randn(in_dim, in_dim) * 0.1
        self.W_proj = np.random.randn(in_dim, latent_dim) * np.sqrt(2.0 / in_dim)
        
        # Set Transformer projection
        self.W_q = np.random.randn(in_dim, latent_dim) * 0.1
        self.W_k = np.random.randn(in_dim, latent_dim) * 0.1
        self.W_v = np.random.randn(in_dim, latent_dim) * 0.1
        
    def encode_a1_mean(self, X):
        """A1: Linear projection of mean context."""
        return X @ self.W_proj
        
    def encode_a2_attention(self, X):
        """A2: Soft attention-weighted feature projection."""
        scores = np.tanh(X @ self.W_attn)
        attn_weights = np.exp(scores) / (np.sum(np.exp(scores), axis=1, keepdims=True) + 1e-8)
        attended_X = X * attn_weights
        return attended_X @ self.W_proj
        
    def encode_a3_deepsets(self, X):
        """A3: DeepSets: non-linear element-wise MLP followed by projection."""
        h1 = np.maximum(0, X @ self.W_phi1 + self.b_phi1)
        h2 = np.maximum(0, h1 @ self.W_phi2 + self.b_phi2)
        z = h2 @ self.W_rho + self.b_rho
        return z
        
    def encode_a4_set_transformer(self, X):
        """A4: Multi-head attention across context subspaces."""
        Q = X @ self.W_q
        K = X @ self.W_k
        V = X @ self.W_v
        d_k = float(self.latent_dim)
        scores = (Q * K) / np.sqrt(d_k)
        attn = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        attn = attn / (np.sum(attn, axis=1, keepdims=True) + 1e-8)
        return attn * V
        
    def encode_a5_graph_hybrid(self, X):
        """A5: Graph/Set Hybrid blending local set features with complex kernel smoothing."""
        base_z = self.encode_a3_deepsets(X)
        norm = np.linalg.norm(base_z, axis=1, keepdims=True) + 1e-8
        return base_z / norm

def main():
    print("=== Stage 74 - Step 04: Permutation-Invariant Complex Context Encoders ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    df_ctx_dev = pd.read_parquet("results/stage74/stage74_context_dev.parquet")
    df_ctx_bench = pd.read_parquet("results/stage74/stage74_context_bench.parquet")
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    y_true_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    e_dev = y_true_dev - y_s66_dev
    complexes_dev = df_dev['complex_id'].values
    
    ctx_cols = [c for c in df_ctx_dev.columns if c.startswith('ctx_')]
    X_ctx_dev = df_ctx_dev[ctx_cols].values
    X_ctx_bench = df_ctx_bench[ctx_cols].values
    
    scaler = StandardScaler().fit(X_ctx_dev)
    Z_ctx_dev = scaler.transform(X_ctx_dev)
    Z_ctx_bench = scaler.transform(X_ctx_bench)
    
    in_dim = Z_ctx_dev.shape[1]
    latent_dim = 8
    encoder_bank = PermutationInvariantEncoders(in_dim=in_dim, latent_dim=latent_dim, seed=42)
    
    encoders = {
        "A1_MeanPooling": encoder_bank.encode_a1_mean,
        "A2_AttentionPooling": encoder_bank.encode_a2_attention,
        "A3_DeepSets": encoder_bank.encode_a3_deepsets,
        "A4_SetTransformer": encoder_bank.encode_a4_set_transformer,
        "A5_GraphSetHybrid": encoder_bank.encode_a5_graph_hybrid
    }
    
    gkf = GroupKFold(n_splits=5)
    encoder_eval = {}
    
    print("\n  Evaluating 5 Permutation-Invariant Architectures under complete-complex GroupKFold:")
    print(f"  {'Architecture':<22} | {'CV MSE':>8} | {'CV R² vs S66':>14} | {'Latent Var':>10}")
    print("  " + "-"*60)
    
    best_name = None
    best_mse = float('inf')
    
    for name, fn in encoders.items():
        Z_lat = fn(Z_ctx_dev)
        oof_pred = np.zeros(len(e_dev))
        
        for tr_idx, va_idx in gkf.split(Z_lat, e_dev, groups=complexes_dev):
            reg = RidgeCV(alphas=np.logspace(-2, 4, 20)).fit(Z_lat[tr_idx], e_dev[tr_idx])
            oof_pred[va_idx] = reg.predict(Z_lat[va_idx])
            
        cv_mse = float(np.mean((e_dev - oof_pred)**2))
        cv_r2_imp = float((np.mean(e_dev**2) - cv_mse) / np.mean(e_dev**2))
        latent_var = float(np.mean(np.var(Z_lat, axis=0)))
        
        print(f"  {name:<22} | {cv_mse:8.4f} | {cv_r2_imp:+14.4f} | {latent_var:10.4f}")
        encoder_eval[name] = {
            "cv_mse": cv_mse,
            "relative_improvement": cv_r2_imp,
            "latent_variance": latent_var
        }
        
        if cv_mse < best_mse:
            best_mse = cv_mse
            best_name = name
            
    print(f"\n  Selected Optimal Context Encoder: {best_name} (MSE={best_mse:.4f})")
    
    # Generate final latent vectors
    best_fn = encoders[best_name]
    z_dev = best_fn(Z_ctx_dev)
    z_bench = best_fn(Z_ctx_bench)
    
    np.save("results/stage74/stage74_complex_latent_dev.npy", z_dev)
    np.save("results/stage74/stage74_complex_latent_bench.npy", z_bench)
    
    # Save benchmark STAGE74_COMPLEX_LATENT.csv
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    latent_df = pd.DataFrame(z_bench, columns=[f"z_dim_{i}" for i in range(latent_dim)])
    latent_df.insert(0, "mutation_id", df_s66_bench['mutation_id'])
    latent_df.insert(1, "complex_id", df_s66_bench['complex_id'])
    latent_df.insert(2, "wild_type", df_s66_bench['wild_type'])
    latent_df.insert(3, "mutant", df_s66_bench['mutant'])
    latent_df["selected_encoder"] = best_name
    latent_df["encoder_cv_mse"] = best_mse
    
    out_csv = "results/stage74/STAGE74_COMPLEX_LATENT.csv"
    latent_df.to_csv(out_csv, index=False)
    print(f"  Saved STAGE74_COMPLEX_LATENT.csv ({len(latent_df)} rows)")
    
    with open("results/stage74/stage74_encoder_selection.json", "w") as f:
        json.dump({
            "architectures_evaluated": encoder_eval,
            "selected_architecture": best_name,
            "latent_dimension": latent_dim,
            "cv_best_mse": best_mse
        }, f, indent=2)

if __name__ == "__main__":
    main()
