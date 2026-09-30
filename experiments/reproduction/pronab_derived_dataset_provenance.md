# ProNAB-Derived Protein–DNA Mutation Dataset Provenance & Specification

## 1. Executive Summary & Provenance
* **Dataset Identifier:** `ProNAB-derived mmCSM-NA protein-DNA mutation benchmark`
* **Raw Download Source:** `http://biosig.unimelb.edu.au/mmcsm_na/static/datasets/single_mutations.csv`
* **Primary Publications:**
  1. Nguyen, T. B., et al. (2021). *mmCSM-NA: accurate prediction of the effects of multiple point mutations on protein–nucleic acid binding affinity*. **NAR Genomics and Bioinformatics**, 3(4), lqab109. DOI: [10.1093/nargab/lqab109](https://doi.org/10.1093/nargab/lqab109)
  2. Pires, D. E. V., & Ascher, D. B. (2017). *mCSM-NA: predicting the effects of mutations on protein–nucleic acids binding affinities*. **Nucleic Acids Research**, 45(W1), W241–W246. DOI: [10.1093/nar/gkx236](https://doi.org/10.1093/nar/gkx236)
  3. Harini, K., et al. (2021). *ProNAB: database for binding affinities of protein-nucleic acid complexes and their mutants*. **Nucleic Acids Research**, 50(D1), D322–D329.
  4. Gromiha, M. M., et al. (2007). *ProNIT: Thermodynamic Database for Protein-Nucleic Acid Interactions*. **Nucleic Acids Research**, 35(suppl_1), D172–D174.

---

## 2. Dataset Lineage & Scientific Basis
ProNIT (Gromiha et al.) and ProNAB (Harini, Gromiha et al., IIT Madras) represent the authoritative international repositories for thermodynamic binding free energy changes (DeltaDeltaG) in protein–nucleic acid complexes upon mutation. 
Because the host server at IIT Madras enforces an automated Barracuda Web Application Firewall (WAF) blocking interactive query submissions via automated and certain client connections, the open peer-reviewed curation published by the Biosig Laboratory (University of Melbourne / Cambridge University) was adopted. This curation compiles the complete set of experimental single-point mutations directly from ProNIT/ProNAB and primary literature.

---

## 3. Dataset Characteristics
* **Total Protein–DNA Single Mutation Records:** **976**
* **Unique Protein–DNA 3D Complexes (PDB):** **93**
* **Target Feature:** Experimental DeltaDeltaG (kcal/mol)
* **Completeness:** 100% (0 missing DeltaDeltaG, 0 missing PDB IDs, 0 duplicate records)
* **Local Raw File:** `A:\project\data\raw\pronab_derived_mmcsm_na_single_mutations_raw.csv`
* **Local Processed File:** `A:\project\data\processed\pronab_derived_protein_dna_mutations.csv`
