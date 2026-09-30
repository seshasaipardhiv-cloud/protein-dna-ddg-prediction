# PDA-MutPred Feature Specification Document

## 1. Overview & Biological Architecture
The PDA-MutPred predictive architecture (Harini et al., *Int. J. Biol. Macromol.* 2026) models the change in binding free energy upon mutation (DeltaDeltaG) in protein-DNA complexes by integrating five orthogonal biological feature dimensions:
1. **Interface Atomic Contacts & Statistical Potentials** (Short-range van der Waals and residue-base contact energetics)
2. **Side-Chain & Backbone Hydrogen Bonding** (Specific polar recognition and interface stability)
3. **Solvent Accessibility & Secondary Structure** (Residue exposure, burial, and conformational context)
4. **Thermodynamic Unfolding Free Energy & Physicochemical Properties** (Intrinsic structural stability impact DeltaDeltaG_fold and amino acid property shifts)
5. **Residue Interaction Network (RIN) Graph Centrality** (Allosteric communication and structural load-bearing centrality)
6. **Macromolecular DNA Context** (Strand topology: double-stranded vs single-stranded DNA)

---

## 2. Detailed Feature Matrix & Calculation Specifications

### Category A: Interface Atomic Contacts & Van der Waals Interactions
* **Feature A1: Interface Atomic Contact Count ($N_{contact}$)**
  * *Biological Meaning:* Total number of intermolecular atomic pairs between the mutated protein residue and DNA within interaction distance.
  * *Input Required:* WT 3D Complex PDB coordinates (`{pdb}.pdb`), residue chain, and position.
  * *Calculation Method:* Distance calculation between all heavy atoms $i$ of the residue and all DNA heavy atoms $j$: $d_{ij} \le r_{vdw}(i) + r_{vdw}(j) + 0.5\text{ \AA}$ using van der Waals radii from `aa_20vdrch.csv` and `dna_4vdrch.csv`.
  * *Required Tool:* BioPython (`Bio.PDB`) + NumPy / SciPy `cKDTree`.
  * *Representation:* Integer ($\ge 0$).
  * *Level:* Residue-Interface level.
  * *Mutation Dependency:* Computed on WT context (and mutant side-chain approximation).

* **Feature A2: Specific Atomic Contact Pair Counts ($N_{CC}, N_{CN}, N_{CO}, N_{NN}, N_{NO}, N_{OO}, N_{CP}, N_{NP}, N_{OP}$)**
  * *Biological Meaning:* Decomposed atomic contact types quantifying hydrophobic, polar, hydrogen-bonded, and electrostatic phosphate-backbone contacts.
  * *Calculation Method:* Enumeration of atomic contact types satisfying the contact threshold.
  * *Representation:* 9 Continuous / Integer features.

* **Feature A3: Statistical Residue-Nucleotide Contact Potential ($E_{pot}$)**
  * *Biological Meaning:* Knowledge-based statistical energy score evaluating residue-base preference.
  * *Calculation Method:* $\sum_{j \in \text{DNA}} M(WT, \text{Base}_j)$ where $M$ is the potential matrix from `potential_res.csv`.
  * *Representation:* Float ($	ext{kcal/mol}$ or arbitrary energy units).

---

### Category B: Hydrogen Bonding & Polar Interactions
* **Feature B1: Side-Chain Hydrogen Bond Count ($N_{HB,side}$)**
  * *Biological Meaning:* Direct side-chain mediated hydrogen bonds with DNA bases or phosphate backbone.
  * *Calculation Method:* Donor-acceptor distance $\le 3.5\text{ \AA}$ and angle $\ge 120^\circ$ using geometric criteria or HBPLUS / Baker-Hubbard algorithm.
  * *Required Tool:* BioPython `Bio.PDB.QCPSuperimposer` / `HBPLUS` / internal geometric engine.
  * *Representation:* Integer ($\ge 0$).

* **Feature B2: Backbone Hydrogen Bond Count ($N_{HB,backbone}$)**
  * *Biological Meaning:* Local secondary structure and peptide backbone hydrogen bonds at the mutation locus.
  * *Representation:* Integer ($\ge 0$).

---

### Category C: Solvent Accessibility & Secondary Structure
* **Feature C1: Complex Relative Solvent Accessibility ($RSA_{complex}$)**
  * *Biological Meaning:* Percentage of residue surface area exposed to solvent in the bound protein-DNA complex.
  * *Calculation Method:* $RSA_{complex} = (ASA_{complex} / \text{MaxASA}_{WT}) \times 100$.
  * *Required Tool:* `NACCESS` / `FreeSASA` / BioPython `ShrakeRupley`.
  * *Representation:* Float ($0.0 - 100.0\%$).

* **Feature C2: Free Protein Relative Solvent Accessibility ($RSA_{free}$)**
  * *Biological Meaning:* Residue solvent exposure in the isolated apo-protein state.
  * *Calculation Method:* Calculated on `apo_{pdb}.pdb` structure.
  * *Representation:* Float ($0.0 - 100.0\%$).

* **Feature C3: Solvent Accessibility Change upon Binding ($\Delta ASA_{bind}$)**
  * *Biological Meaning:* Direct burial of surface area upon DNA binding: $\Delta ASA_{bind} = ASA_{free} - ASA_{complex}$.
  * *Representation:* Float ($\text{\AA}^2$).

* **Feature C4: Secondary Structure State ($SS_{helix}, SS_{sheet}, SS_{coil}, SS_{turn}$)**
  * *Biological Meaning:* Local backbone conformation at the mutation site.
  * *Calculation Method:* DSSP algorithm assignment.
  * *Required Tool:* `DSSP` / `mkdssp` / BioPython `Bio.PDB.DSSP`.
  * *Representation:* One-hot encoded vector (4 dimensions).

---

### Category D: Stability Changes & Physicochemical Shifts
* **Feature D1: Protein Unfolding Free Energy Change ($\Delta\Delta G_{fold}$)**
  * *Biological Meaning:* Change in intrinsic protein stability upon point mutation: $\Delta\Delta G_{fold} = \Delta G_{mut,fold} - \Delta G_{wt,fold}$.
  * *Calculation Method:* FoldX `BuildModel` command or empirical energy force field.
  * *Required Tool:* `FoldX` (v4/v5) / PyRosetta / empirical stability model.
  * *Representation:* Float ($	ext{kcal/mol}$).

* **Feature D2: Difference in Hydropathy ($\Delta Hydro$)**
  * *Biological Meaning:* Hydrophobicity shift between WT and mutant amino acid.
  * *Calculation Method:* $\Delta Hydro = Hydro_{mut} - Hydro_{wt}$ (Kyte-Doolittle scale).
  * *Representation:* Float ($-9.0$ to $+9.0$).

* **Feature D3: Difference in Molecular Volume ($\Delta Vol$)**
  * *Biological Meaning:* Steric side-chain volume difference: $\Delta Vol = Vol_{mut} - Vol_{wt}$ (Zamyatnin van der Waals volume in $\text{\AA}^3$).
  * *Representation:* Float.

* **Feature D4: Difference in Net Charge ($\Delta Charge$)**
  * *Biological Meaning:* Electrostatic formal charge change at physiological pH ($+1$ for Arg/Lys, $-1$ for Asp/Glu, $0$ for others).
  * *Representation:* Integer ($-2$ to $+2$).

* **Feature D5: Difference in Isoelectric Point ($\Delta pI$)**
  * *Biological Meaning:* Shift in side-chain ionization tendency.
  * *Representation:* Float.

* **Feature D6: Difference in Molecular Weight ($\Delta MW$)**
  * *Biological Meaning:* Mass difference: $MW_{mut} - MW_{wt}$.
  * *Representation:* Float ($	ext{Da}$).

---

### Category E: Residue Interaction Network (RIN) Graph Features
* **Feature E1: Closeness Centrality ($C_{close}$)**
  * *Biological Meaning:* Reciprocal of the sum of shortest path distances from the mutation residue to all other residues in the complex contact graph. Measures global communication efficiency.
  * *Calculation Method:* Graph constructed with nodes = residues, edges = $C_\alpha-C_\alpha$ distance $\le 7.0\text{ \AA}$. $C_{close}(v) = (N-1) / \sum_{u \ne v} d(v,u)$.
  * *Required Tool:* `networkx` / `biographs`.
  * *Representation:* Float ($0.0 - 1.0$).

* **Feature E2: Degree Centrality ($C_{deg}$)**
  * *Biological Meaning:* Local residue packing and coordination number in the contact network: $C_{deg}(v) = \text{degree}(v) / (N-1)$.
  * *Representation:* Float ($0.0 - 1.0$).

* **Feature E3: Betweenness Centrality ($C_{bet}$)**
  * *Biological Meaning:* Fraction of all shortest paths passing through the mutated residue. Measures bottleneck load-bearing capacity.
  * *Representation:* Float ($0.0 - 1.0$).

---

### Category F: DNA Macromolecular Context
* **Feature F1: DNA Strandedness ($DNA_{ds}$)**
  * *Biological Meaning:* Binary indicator whether the DNA target is double-stranded ($1$) or single-stranded ($0$).
  * *Calculation Method:* Evaluated via DSSR (`x3dna-dssr`) or base-pairing detection.
  * *Representation:* Binary ($0$ or $1$).
