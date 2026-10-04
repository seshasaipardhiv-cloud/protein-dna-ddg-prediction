# Stage 12: Future Generalization Benchmark Specification

## 1. Overview & Non-Contamination Principle
The existing Stage 10/11 frozen benchmark (`frozen_benchmark_manifest_stage10.csv`, SHA-256: `51db0fa2dd31`) remains permanently frozen. The proposed benchmarks below are designed for future model generations.

## 2. Benchmark D — Strict Structural Sequence-Unseen (<30% Identity)
- Candidate pool strictly <30% sequence identity to training: **148** pairs
- High-quality (Gold + Silver) strict <30% pairs: **115** pairs
- **Status:** Empirically determined candidate pool for future zero-shot evaluation.

## 3. Benchmark E — Family-Unseen Generalization
- Leave-One-Family-Out protocol evaluates whether a model trained on homeodomains and endonucleases generalizes to Zinc Fingers or bZIPs.
- Primary candidate holdout family: **Zinc Finger** (N = 10 pairs) or **ETS Factor** (N = 6 pairs).

## 4. Benchmark F — Interface-Unseen Generalization
- Filters test complexes based on structural interface graph dissimilarity rather than global sequence identity alone.
