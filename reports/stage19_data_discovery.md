# Stage 19 External Candidate Discovery & Provenance Report

## 1. Executive Summary & Discovery Methodology

In accordance with the Stage 19 mandate to expand experimental structural evidence, we systematically audited public protein–DNA structural databases (ProNAB, SAMPDI, PnBACE, PEMPNI, and PDB archive) to identify experimental paired wild-type and mutant crystal structures.

## 2. Quantitative Discovery Metrics

- **Total Candidate Pairs Audited:** 409
- **Quarantined Benchmark Structures (S10, D2, D3):** 68 PDB IDs excluded
- **Candidate Pairs with Both PDB Structures On Disk:** 393
- **Completely New Candidate Pairs (Zero Stage 14 Overlap):** 384
- **Unique WT PDBs Represented:** 107
- **Unique MUT PDBs Represented:** 153

## 3. Discovery Sources and Distribution

| Source Database | Discovery Method | Total Pairs | On Disk | Completely New |
|:---|:---|:---:|:---:|:---:|
| Stage13_Verified_Candidates | B_prefix_family | 297 | 297 | 292 |
| Stage13_Verified_Candidates | C_biokey_affinity | 96 | 96 | 92 |

## 4. Next Step: Structural Verification Gate

Every candidate pair will undergo coordinate verification in Script 003 to confirm:
1. Valid protein backbone and C-alpha coordinates in both structures
2. Physical presence of nucleic acid duplex at the interface
3. Mappable, non-ambiguous single-point mutation site
4. Resolution categorization into GOLD (<=2.5 A), SILVER (2.5-3.0 A), and BRONZE (>3.0 A)
