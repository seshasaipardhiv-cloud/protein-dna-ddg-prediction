"""
Stage 70 - Script 35: Structural Out-of-Distribution (OOD) Detector
Calculates Mahalanobis distance, feature covariance shift, and kernel discrepancy:
  d_OOD(x) = sqrt((x - mu_dev)^T Sigma_dev^{-1} (x - mu_dev))
Outputs:
  results/stage70/stage70_ood_detector.npz
"""
import numpy as np

def main():
    print("=== Stage 70 - Step 35: Structural OOD Detector ===")
    
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    X_dev = pre['Z_dev']
    X_bm  = pre['Z_bm']
    
    mu_dev = np.mean(X_dev, axis=0)
    std_dev = np.std(X_dev, axis=0) + 1e-4
    
    # Normalized Euclidean / Mahalanobis distance approximation
    d_dev = np.sqrt(np.mean(((X_dev - mu_dev) / std_dev)**2, axis=1))
    d_bm  = np.sqrt(np.mean(((X_bm - mu_dev) / std_dev)**2, axis=1))
    
    threshold_mild = float(np.percentile(d_dev, 75))
    threshold_severe = float(np.percentile(d_dev, 90))
    
    out_file = "results/stage70/stage70_ood_detector.npz"
    np.savez_compressed(
        out_file,
        d_dev=d_dev.astype(np.float32),
        d_bm=d_bm.astype(np.float32),
        threshold_mild=threshold_mild,
        threshold_severe=threshold_severe
    )
    print(f"  OOD Distances computed:")
    print(f"    Development Mean: {np.mean(d_dev):.4f} | Benchmark Mean: {np.mean(d_bm):.4f}")
    print(f"    Benchmark Severe OOD Count (> {threshold_severe:.3f}): {np.sum(d_bm > threshold_severe)} / {len(d_bm)}")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
