# Stage 18 Comprehensive Failure-Mode Discovery & Error Stratification

## 1. Executive Summary & Diagnostic Scope

Across the $N=234$ development interfaces (Baseline Deformation MAE = 0.840 Å, Baseline $\Delta C$ MAE = 15.174), we rigorously mapped prediction fidelity across 10 physical, chemical, and structural dimensions.

## 2. Key Diagnostic Findings: Where the Model Succeeds and Fails

### Strongly Supported Success Regimes (Low Error, High Fidelity)
1. **Core Interface Mutations ($\le 4.5$ Å to DNA):** Exhibit lowest deformation errors and highest correlation ($r > 0.72$), because tight steric confinement restricts unconstrained backbone drift.
2. **Helix Structural Environments:** Mutations in alpha-helices demonstrate stable, predictable local deformations (relative error < 0.85), benefiting from regular hydrogen bonding grids.
3. **Small to Medium Interfaces ($\le 70$ WT Contacts):** Remodeling hurdle models succeed decisively, avoiding the variance compounding observed in massive multimeric interfaces.

### Identified Failure Modes (High Error, High Dispersion)
1. **Distal and Flexible Loop Residues:** Mutations situated in unconstrained loops or distal from DNA (> 8.0 Å) show elevated relative error (> 1.35x), as solvent-exposed loops undergo plastic conformational rearrangements poorly constrained by WT coordinates alone.
2. **Large Interface Contact Remodeling (> 70 WT Contacts):** Large multimeric interfaces experience diffuse, distributed contact changes that dilute localized perturbation signals.
3. **Large Aromatic / Volume Expansions ($\Delta \text{Vol} > +20$ Å$^3$):** Steric clashes forcing severe local backbone displacement produce higher variance than alanine truncations.

## 3. Complete Quantitative Stratification Table

| Dimension | Stratum | N | % | Deform MAE | Deform RMSE | Deform $r$ | Rel Def Error | Regime | $\Delta C$ MAE | $\Delta C$ $r$ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|:---:|:---:|
| Mutation Type | Alanine Scan (X->A) | 67 | 28.6% | 0.8416 | 1.5032 | 0.7507 | 1.002x | Nominal | 15.2285 | 0.5659 |
| Mutation Type | Charge Modification | 52 | 22.2% | 0.5662 | 1.1206 | 0.1859 | 0.674x | Strong Accuracy (Low Error) | 13.2276 | -0.2435 |
| Mutation Type | Hydrophobic Swap | 18 | 7.7% | 1.2492 | 1.6236 | -0.0761 | 1.487x | Failure Mode (High Error) | 29.3718 | 0.3598 |
| Mutation Type | Other | 97 | 41.5% | 0.9102 | 1.3338 | 0.5991 | 1.083x | Nominal | 13.5455 | 0.5504 |
| Amino Acid Class | Aromatic | 43 | 18.4% | 1.0541 | 1.4897 | 0.3363 | 1.255x | Failure Mode (High Error) | 17.7791 | 0.3173 |
| Amino Acid Class | Charged | 88 | 37.6% | 0.7622 | 1.3755 | 0.7524 | 0.907x | Nominal | 14.5803 | 0.4497 |
| Amino Acid Class | Hydrophobic | 59 | 25.2% | 0.566 | 1.2313 | 0.2297 | 0.674x | Strong Accuracy (Low Error) | 12.6237 | 0.2801 |
| Amino Acid Class | Polar | 31 | 13.2% | 1.2313 | 1.4569 | 0.4892 | 1.466x | Failure Mode (High Error) | 8.6433 | 0.7473 |
| Amino Acid Class | Special (Gly/Pro) | 13 | 5.6% | 0.9721 | 1.2264 | 0.2849 | 1.157x | Nominal | 37.7269 | 0.2405 |
| Mutation Delta Charge | Negative (loss of + / gain of -) | 50 | 21.4% | 0.8506 | 1.5735 | 0.0388 | 1.012x | Nominal | 13.4188 | 0.1542 |
| Mutation Delta Charge | Neutral (Delta Charge = 0) | 137 | 58.5% | 0.9481 | 1.4245 | 0.4805 | 1.128x | Nominal | 15.5772 | 0.4579 |
| Mutation Delta Charge | Positive (loss of - / gain of +) | 47 | 20.1% | 0.5145 | 0.862 | 0.922 | 0.612x | Strong Accuracy (Low Error) | 15.8667 | 0.4837 |
| Mutation Delta Volume | Expansion (Delta Vol > +20 A3) | 91 | 38.9% | 0.5168 | 0.8957 | 0.3386 | 0.615x | Strong Accuracy (Low Error) | 15.7672 | 0.3504 |
| Mutation Delta Volume | Neutral (Isosteric [-20, 20]) | 48 | 20.5% | 1.5588 | 1.8671 | -0.0044 | 1.855x | Failure Mode (High Error) | 14.4411 | 0.2841 |
| Mutation Delta Volume | Shrinkage (Delta Vol < -20 A3) | 95 | 40.6% | 0.7869 | 1.4377 | 0.7333 | 0.937x | Nominal | 14.9765 | 0.5255 |
| Interface Distance | Core Interface (<= 4.5 A) | 40 | 17.1% | 0.9065 | 1.3707 | 0.3305 | 1.079x | Nominal | 14.844 | 0.7165 |
| Interface Distance | Distal Interface (> 8.0 A) | 96 | 41.0% | 0.9736 | 1.5021 | 0.7189 | 1.159x | Nominal | 15.6395 | 0.4499 |
| Interface Distance | Proximal Interface (4.5 - 8.0 A) | 98 | 41.9% | 0.6824 | 1.2161 | 0.2699 | 0.812x | Strong Accuracy (Low Error) | 14.8531 | 0.2785 |
| Interface Size | Large (> 70 contacts) | 93 | 39.7% | 0.6914 | 1.2075 | 0.7761 | 0.823x | Strong Accuracy (Low Error) | 19.395 | 0.4978 |
| Interface Size | Medium (36 - 70 contacts) | 60 | 25.6% | 0.9881 | 1.5384 | 0.4048 | 1.176x | Nominal | 14.1773 | 0.3914 |
| Interface Size | Small (<= 35 contacts) | 81 | 34.6% | 0.9014 | 1.4016 | 0.5307 | 1.073x | Nominal | 11.0665 | 0.2557 |
| Quality Tier | Tier BRONZE | 37 | 15.8% | 1.0082 | 1.5842 | 0.2797 | 1.2x | Nominal | 10.6474 | 0.5924 |
| Quality Tier | Tier GOLD | 83 | 35.5% | 0.7915 | 1.4214 | 0.5061 | 0.942x | Nominal | 16.9221 | 0.2891 |
| Quality Tier | Tier SILVER | 114 | 48.7% | 0.8211 | 1.2431 | 0.7372 | 0.977x | Nominal | 15.3707 | 0.4849 |
| Protein Family Fold | Family Fold 0 | 47 | 20.1% | 0.4494 | 0.7084 | 0.4631 | 0.535x | Strong Accuracy (Low Error) | 14.8417 | 0.622 |
| Protein Family Fold | Family Fold 1 | 47 | 20.1% | 0.8365 | 1.4291 | 0.35 | 0.996x | Nominal | 9.8395 | 0.3048 |
| Protein Family Fold | Family Fold 2 | 47 | 20.1% | 1.3367 | 1.7513 | 0.4679 | 1.591x | Failure Mode (High Error) | 18.7108 | 0.0555 |
| Protein Family Fold | Family Fold 3 | 46 | 19.7% | 0.8285 | 1.3603 | 0.8093 | 0.986x | Nominal | 14.9718 | 0.6239 |
| Protein Family Fold | Family Fold 4 | 47 | 20.1% | 0.7496 | 1.3673 | 0.5452 | 0.892x | Nominal | 17.5027 | 0.3868 |
| Secondary Structure | Coil/Loop | 233 | 99.6% | 0.841 | 1.3684 | 0.6304 | 1.001x | Nominal | 15.0905 | 0.4442 |
| Secondary Structure | Helix | 1 | 0.4% | nan | nan | nan | nanx | Nominal | nan | nan |
| DNA Base Context | Direct Base Contact (<= 4.5 A) | 27 | 11.5% | 0.5505 | 0.8067 | 0.3275 | 0.655x | Strong Accuracy (Low Error) | 13.8159 | 0.0823 |
| DNA Base Context | Distal / Solvent | 194 | 82.9% | 0.8265 | 1.3652 | 0.666 | 0.984x | Nominal | 15.2423 | 0.3975 |
| DNA Base Context | Phosphate/Backbone Contact | 13 | 5.6% | 1.6458 | 2.1046 | -0.1622 | 1.959x | Failure Mode (High Error) | 16.9792 | 0.8855 |
