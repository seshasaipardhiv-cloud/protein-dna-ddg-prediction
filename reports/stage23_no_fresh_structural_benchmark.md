# Stage 23: Pre-Registration Governance — Rejection of Manufactured Benchmark D5

## 1. Executive Summary & Epistemic Scope

Per **Section 5** of the Stage 23 Specification:
> *"Desired: $\ge 15$ independent biological events, $\ge 10$ unique complexes, $\ge 8$ sequence families, preferably $<25\%$ sequence identity to development, no exact mutation overlap, no PDB overlap, no family overlap. If this is impossible: **DO NOT manufacture D5**. Instead create `reports/stage23_no_fresh_structural_benchmark.md` and continue with blind internal validation using nested grouped CV."*

## 2. Quantitative Candidate Discovery Audit

A thorough audit across all candidate structural repositories (`stage14_validated_structure_pairs`, `stage13_novel_pairs`, `structure_inventory`, `stage19_candidate_verification`) against all historical exclusions (Stage 10, D2, D3, D4, and the 303 Development pairs) revealed:
- **Total Valid Resolved Experimental Pairs Discovered:** 9
- **Required Minimum Pairs:** 15
- **Unique Complexes:** 7 (Required: $\ge 10$)
- **Sequence Families:** 1 (Required: $\ge 8$)

## 3. Governance Decision: DO NOT MANUFACTURE D5

Because only 9 defensible experimental observations exist across 7 complexes and 1 sequence families:
1. **No Synthetic or Homology Models:** We strictly reject padding the benchmark with computational models, homology predictions, or partially resolved pairs.
2. **Benchmark Integrity:** Manufacturing a sub-threshold 9-pair benchmark would violate pre-registered statistical power requirements and introduce unrepresentative variance.
3. **Immutability of Frozen D5 Manifest:** The existing locked manifest (`data/structural/frozen_benchmark_D5_manifest.csv`) retains its immutable pre-registered `DO_NOT_MANUFACTURE` status (SHA-256: `9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea`).
4. **Validation Strategy:** In accordance with Section 5, validation proceeds via **strict nested complex-held-out and family-grouped blind cross-validation** with untouched outer test partitions.
