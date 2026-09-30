# Stage 1.1 Data Dictionary & Mathematical Foundations

**Version:** `unified_2026_stage1_1`  
**Purpose:** Establish formal, unambiguous definitions for all data entities, quality tiers, experimental representations, and structural levels across the protein–DNA interaction ecosystem.

---

## 1. Core Entity Hierarchy

```
[Experiment / Literature Source]
           │
           ▼
     [Observation]  (1 publication, 1 measurement, 1 condition: pH, T, method)
           │
           │ (Deduplication / Grouping by biological variant event)
           ▼
     [Mutation]     (Abstract single-point amino acid or DNA base-pair change)
           │
           ▼
     [Complex]      (Specific quaternary complex of protein & DNA chains in a PDB structure)
           │
           ▼
     [Structure]    (Crystallographic / cryo-EM model, biological assembly)
           │
           ▼
       [PDB ID]     (4-character RCSB archive accession code)
```

### Authoritative Definitions

1. **Observation (`observation_id`)**:
   - An individual experimental determination of $\Delta\Delta G$ or interaction affinity reported in a scientific paper or repository under specified physical conditions ($T$, $\text{pH}$, ionic strength, assay method).
   - Multiple observations may report on the same biological mutation across different papers, assays, or laboratories.
   - Format: `OBS_{source_id}_{pdb_id}_{chain_id}_{mutation}_{hash}`.

2. **Mutation (`mutation_id`)**:
   - A distinct biological mutation event occurring at a specific sequence position within a specific macromolecular chain.
   - Distinct from observation count: If 3 publications test Arg102Ala in PDB 1AAY, there are 3 observations but exactly 1 mutation.
   - Formats:
     - Protein single point: `MUT_P_{pdb_id}_{chain_id}_{wt}{pos}{mut}` (e.g. `MUT_P_1AAY_A_R102A`)
     - DNA single base pair: `MUT_D_BP_{pdb_id}_{ref_strand}_{wt_bp}{pos}{mut_bp}` (e.g. `MUT_D_BP_1AAY_B_CG3AT`)
     - DNA single base: `MUT_D_SB_{pdb_id}_{strand}_{wt_base}{pos}{mut_base}` (e.g. `MUT_D_SB_1AAY_B_C3A`)

3. **Mutation Group (`mutation_group`)**:
   - The collection of all experimental observations associated with a given `mutation_id`. Contains descriptive statistics: `mean_ddg`, `median_ddg`, `std_ddg`, `mad_ddg`, `min_ddg`, `max_ddg`, `observation_count`, `publication_count`.

4. **Complex (`complex_id`)**:
   - A specific quaternary interaction entity defined by a PDB structure and its interacting protein and nucleic acid chain sets.
   - Format: `COMPLEX_{pdb_id}_{sorted_prot_chains}_{sorted_dna_chains}` (e.g. `COMPLEX_1AAY_A_BC`).

5. **PDB (`pdb_id`)**:
   - The 4-character identifier corresponding to an entry in the Protein Data Bank (e.g., `1AAY`). One PDB may contain multiple biological assemblies or distinct protein–DNA complexes.

6. **Biological Assembly (`biological_assembly_id`)**:
   - The biologically functional quaternary state assigned by PDB/PISA (e.g., assembly `1`, `2`).

7. **Structure (`structure_id`)**:
   - An immutable 3D coordinate model corresponding to a PDB entry and biological assembly.
   - Format: `STRUCT_{pdb_id}_{assembly_id}` (e.g. `STRUCT_1AAY_1`).

8. **Interaction Example (`interaction_id`)**:
   - A wild-type protein–DNA interface possessing crystallographic coordinates and interface contact metrics ($d < 5.0$ Å).
   - Format: `INT_{source_id}_{pdb_id}_{prot_chains}_{dna_chains}`.

9. **Affinity Example**:
   - An interaction example possessing a direct experimental thermodynamic binding measurement ($K_d$, $K_a$, $\Delta G^\circ$).

---

## 2. Five Quality Tiers

| Tier | Name | Definition | Inclusion Criteria |
| :--- | :--- | :--- | :--- |
| **Tier A** | **Gold Supervised** | High-confidence supervised training samples | Verified WT residue in crystallographic coordinates, standard amino acids/nucleotides, unambiguous chain mapping, experimental disagreement $\sigma_{\Delta\Delta G} \le 1.0$ kcal/mol. |
| **Tier B** | **Silver Supervised** | Auxiliary supervised samples | Validated mutation with uncached PDB coordinates, non-Watson-Crick wild-type base pairs (e.g. 5GKF), or experimental variance $\sigma_{\Delta\Delta G} > 1.0$ kcal/mol preserved for uncertainty modeling. |
| **Tier C** | **Interaction Supervision** | Wild-type complexes with thermodynamic affinity | Structurally characterized wild-type complex with experimentally measured $\Delta G^\circ$, $K_d$, or $K_a$. Zero synthetic/manufactured $\Delta\Delta G$ labels. |
| **Tier D** | **Structural Pretraining** | Wild-type complexes without affinity labels | Structurally characterized wild-type protein–DNA interface with contact map and geometric graph coordinates for self-supervised representation pretraining. `has_affinity_label = False`. |
| **Tier E** | **Quarantine** | Excluded observations | Incompatible nucleic acids (RNA/hybrid), unparseable residue numbering, synthetic control constructs, or non-viable experimental conditions. Preserved with explicit quarantine codes. |

---

## 3. Mutation Type Taxonomy

Stage 1.1 strictly restricts `mutation_type` to the following controlled vocabulary:

1. `protein_single_point`: Exactly one amino acid substituted by another in a protein chain (e.g., `Arg102Ala`).
2. `dna_single_base`: Exactly one nucleotide substituted in a single strand of DNA (e.g., `C3A` on chain B).
3. `dna_single_base_pair`: A coordinated substitution of a paired Watson–Crick base pair in double-stranded DNA (e.g., `C:G` at base pair 3 mutated to `A:T`).
4. `protein_multiple_point`: Two or more simultaneous amino-acid substitutions in the same protein construct.
5. `dna_multiple_point`: Two or more simultaneous nucleotide substitutions in DNA.
6. `other`: Insertions, deletions, unnatural amino acids, or chemically modified bases.

### DNA Reverse-Complement Normalization
For double-stranded DNA, a base-pair substitution $W_1:W_2 \rightarrow M_1:M_2$ observed from strand 1 is biologically equivalent to $W_2:W_1 \rightarrow M_2:M_1$ observed from strand 2.
- **Reference Orientation Rule:** The base pair is canonically labeled by sorting the base pair alphabetically ($A:T$ before $T:A$; $C:G$ before $G:C$).
- **Canonical Biological Key:** `D_BP_{pdb_id}_{pos}_{norm_wt}_{norm_mut}`.

---

## 4. Thermodynamic Normalization Formulas

All equilibrium binding constants are converted to standard Gibbs free energy of binding $\Delta G^\circ$ at standard state concentration $c^\circ = 1\text{ M}$:

$$\Delta G^\circ = R T \ln\left(\frac{K_d}{1\text{ M}}\right)$$
$$\Delta G^\circ = -R T \ln\left(K_a \cdot 1\text{ M}\right)$$

where:
- $R = 1.98720425864083 \times 10^{-3} \text{ kcal}/(\text{mol}\cdot\text{K})$ (Molar Gas Constant)
- $T$: Absolute temperature in Kelvin ($T = T_{^\circ\text{C}} + 273.15$).
- If experimental temperature is unrecorded: `derived_dG_status = unavailable` (temperature is NEVER invented).

### Canonical Binding Affinity Change ($\Delta\Delta G$)
Project standard convention:
$$\Delta\Delta G = \Delta G^\circ_{\text{WT}} - \Delta G^\circ_{\text{MUT}}$$
- $\Delta\Delta G < 0$: Destabilizing mutation (weaker binding).
- $\Delta\Delta G > 0$: Stabilizing mutation (stronger binding).
- External sources using $\Delta G_{\text{MUT}} - \Delta G_{\text{WT}}$ (destabilization $> 0$) are normalized by multiplication by $-1.0$.

---

## 5. Experimental Conflict Classification

For mutations with multiple experimental observations ($N_{\text{obs}} \ge 2$), experimental disagreement is quantified by standard deviation $\sigma_{\Delta\Delta G}$ and classified:

- `none`: $N_{\text{obs}} = 1$ or $\sigma_{\Delta\Delta G} = 0.0$ kcal/mol.
- `low`: $0.0 < \sigma_{\Delta\Delta G} \le 0.5$ kcal/mol (within typical experimental error).
- `moderate`: $0.5 < \sigma_{\Delta\Delta G} \le 1.0$ kcal/mol (meaningful inter-laboratory variance).
- `high`: $\sigma_{\Delta\Delta G} > 1.0$ kcal/mol (severe conflict; flagged and routed to uncertainty modeling).

---

## 6. Mathematical Accounting Invariants

The following invariants MUST hold across all Stage 1.1 tables:

1. **Unique Mutation Identity:**
   $$\text{unique\_protein\_mutations} = \text{gold\_protein\_mutations} + \text{silver\_protein\_mutations}$$
   $$\text{unique\_dna\_mutations} = \text{gold\_dna\_mutations} + \text{silver\_dna\_mutations}$$
   $$\text{total\_unique\_mutations} = \text{unique\_protein\_mutations} + \text{unique\_dna\_mutations}$$

2. **Clean Training Pool Partition:**
   $$\text{clean\_train\_mutations} = (\text{gold} - \text{bench\_gold}) + (\text{silver} - \text{bench\_silver})$$
   $$\text{EXACT\_BENCHMARK\_OVERLAP} = 0, \quad \text{PDB\_COMPLEX\_OVERLAP} = 0$$

3. **PDB vs Complex Hierarchy:**
   $$\text{unique\_pdb\_ids} = \text{mutation\_pdb\_ids} \cup \text{interaction\_pdb\_ids}$$
   $$\text{unique\_complex\_ids} \le \sum_{\text{PDB}} \text{complexes\_in\_PDB}$$
   $$\text{affinity\_complexes} + \text{structural\_complexes} = \text{total\_interaction\_complexes}$$
