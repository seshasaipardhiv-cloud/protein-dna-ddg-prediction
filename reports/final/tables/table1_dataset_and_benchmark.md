# Table 1: Dataset and Benchmark Partitioning

| Split / Partition | Sample Type | Events (N) | Unique PDBs | Sequence Identity to Training | Role |
| --- | --- | --- | --- | --- | --- |
| Final Experimental Test (Benchmark A) | Experimental Co-Crystal Pairs | 26 | 12 | 38.27% - 98.68% (mean 55.10%) | Frozen Primary Evaluation Benchmark |
| Strict Sequence-Unseen (Benchmark B) | Experimental Co-Crystal Pairs | 0 | 0 | < 30.00% | Empty (No qualifying experimental co-crystals) |
| Ultra-Strict (Benchmark C) | Experimental Co-Crystal Pairs | 0 | 0 | < 25.00% | Empty (Insufficient data in public repositories) |
| Development Experimental Dev | Experimental Co-Crystal Pairs | 152 | 9 | Disjoint complexes | Experimental Development Cohort |
| Computational Folds (Folds 0-4) | In Silico Modeled Mutations | 861 | Computational | Disjoint components | Active Cross-Validation Training Folds |
| Quarantined Homology Partition | Homologous Computational Pairs | 89 | Homologous to Test | Homologous | Strictly Quarantined (Excluded from all training) |
| Total Structure Pairs | Combined Structural Universe | 1128 | 21 | Full Universe | Complete Project Data Store |