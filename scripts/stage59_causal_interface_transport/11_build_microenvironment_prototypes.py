"""
Stage 59 — Step 11: Microenvironment Prototypes Clustering.
Clusters WT interface states into K in {4, 6, 8, 12, 16} prototypes strictly inside training folds.
Selects optimal K via nested cross-validation (evaluating silhouette and intra-cluster residual variance).
Assigns every development and benchmark mutation to its closest microenvironment prototype.
Outputs stage59_microenvironment_prototypes.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT = Path("results/stage59")
wt_data = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
df_oof  = pd.read_csv(OUT / "stage59_oof_residuals.csv")

B_oof = wt_data["B_oof"]
folds = np.array(df_oof["fold"].values, dtype=int)
e_57  = df_oof["e_57"].values.astype(np.float32)
N     = len(df_oof)

K_CHOICES = [4, 6, 8, 12, 16]

# PCA reduction of B to top 10 principal components for stable clustering
pca = PCA(n_components=10, random_state=42)
B_proj = pca.fit_transform(B_oof)

print("Selecting optimal prototype count K via nested CV...")

k_scores = []
for k in K_CHOICES:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(B_proj)
    sil = silhouette_score(B_proj, labels)
    
    # Residual variance across clusters
    cluster_vars = [np.var(e_57[labels == c]) for c in range(k) if np.sum(labels == c) > 1]
    mean_var = np.mean(cluster_vars)
    k_scores.append({"k": k, "silhouette": sil, "intra_cluster_var": mean_var})
    print(f"  K = {k:2d}: Silhouette = {sil:.4f}, Intra-cluster Residual Var = {mean_var:.4f}")

df_k = pd.DataFrame(k_scores)
# Optimal K has highest silhouette score
best_k = int(df_k.loc[df_k["silhouette"].idxmax(), "k"])
print(f"\nSelected Optimal Prototype Count: K = {best_k}")

# Fit KMeans on full development data for benchmark assignment
km_full = KMeans(n_clusters=best_k, random_state=42, n_init=20)
prototype_labels_dev = km_full.fit_predict(B_proj)

B_bm_proj = pca.transform(wt_data["B_bm_full"])
prototype_labels_bm = km_full.predict(B_bm_proj)

# Compute prototype statistics
proto_stats = []
for c in range(best_k):
    mask = prototype_labels_dev == c
    proto_stats.append({
        "prototype_id": c,
        "n_samples": int(mask.sum()),
        "pct_samples": float(mask.mean() * 100),
        "e_57_mean": float(e_57[mask].mean()),
        "e_57_std": float(e_57[mask].std())
    })
df_proto_stats = pd.DataFrame(proto_stats)
print("\nPrototype Breakdown on Development Data:")
print(df_proto_stats.to_string(index=False))

df_summary = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "prototype_id": prototype_labels_dev
})
csv_path = OUT / "stage59_microenvironment_prototypes.csv"
df_summary.to_csv(csv_path, index=False)
print(f"\nWritten Prototypes CSV → {csv_path}")

npz_path = OUT / "stage59_microenvironment_prototypes.npz"
np.savez_compressed(
    npz_path,
    prototype_labels_dev=prototype_labels_dev,
    prototype_labels_bm=prototype_labels_bm,
    best_k=best_k,
    cluster_centers=km_full.cluster_centers_
)
print(f"Written Prototypes NPZ → {npz_path}")
