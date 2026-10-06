# Stage 21 Benchmark D5 Pre-Registration & Discovery Audit

## 1. Executive Summary & Section 21 Mandate

In Stage 20, Benchmark D4 ($N=20$) was prospective and frozen, but has now been exposed. Stage 21 Section 21 specified that a fresh Benchmark D5 should be constructed **only if** at least 12 independent, defensible experimental WT→MUT observations could be verified without violating independence.

### Pre-Registered Non-Negotiable Rule (Section 21):
> **If fewer than 12 defensible observations exist: DO NOT MANUFACTURE D5.**  
> In that case: perform architecture selection on development only, retain D4 as historical evidence, and report that another unseen benchmark could not be constructed.

## 2. Systematic Forensic Search Findings

- **Historically Utilized Structures:** 161 PDB IDs across Development ($N=303$), D4 ($N=20$), D3 ($N=15$), D2 ($N=15$), and Stage 10 ($N=25$).
- **Historically Utilized Pairs:** 367 unique WT/MUT pairs.
- **Unused Candidate Inventory:**
  - `structure_inventory.parquet`: All 178 experimental Tier A pairs are already allocated. The remaining 2,823 pairs are in-silico computational models (`experimental_flag == False`), which are strictly forbidden.
  - `stage19_candidate_verification.parquet`: All 304 unused pairs were previously rejected during quality control (<50% sequence identity, NMR solution structures, or zero mutations).
  - `stage13_novel_pairs.parquet`: All 68 pairs contain at least one PDB already utilized in earlier stages.
- **Total Defensible Experimental Observations Discovered:** `9` (Threshold: $\ge 12$).

## 3. Formal Pre-Registration Governance Verdict

### Status: `DO_NOT_MANUFACTURE`
**Rationale:** Discovered 9 defensible experimental observations, which is below the pre-registered minimum threshold of 12. In strict adherence to Section 21 governance, Benchmark D5 is NOT manufactured to prevent leakage or synthetic benchmark generation.

### Consequence for Model Selection (Section 23 & 32):
1. Architecture selection will be governed strictly by development 5-fold Family-Grouped Cross-Validation ($R^2$, MAE, Pearson $r$) and seed robustness.
2. Benchmark D4 remains permanently frozen as historical exposed prospective evidence.
3. Zero artificial, computational, or leaky observations were admitted into the evaluation pipeline.
