# Stage 10 Target Definitions

These definitions are identical to Stage 9 and verified unchanged by data integrity audit.

## ΔContacts
`TARGET_delta_contacts = wt_contacts_count - mut_contacts_count`  
Contact: any heavy-atom protein–DNA pair within **4.5 Å**.  
Sign: negative = contacts lost, positive = contacts gained.

## ΔH-Bonds
`TARGET_delta_hbonds = wt_hbonds - mut_hbonds`  
H-bond: donor–acceptor distance ≤3.5 Å and angle ≥120°.  
Sign: negative = bonds lost, positive = bonds gained.

## Edge Contact-Loss
Binary edge-level: `contacts_lost > 0` (per candidate protein–DNA edge).  
Evaluated with AUROC and Brier score.

## Edge Contact-Gain
Binary edge-level: `contacts_gained > 0` (per candidate protein–DNA edge).  
Evaluated with AUROC.

## Internal Deformation / Cα Displacement
`TARGET_ca_displacement`: per-residue mean Cα RMSD after global superposition.  
Global superposition: Kabsch alignment on backbone Cα atoms.

## DNA Major Groove Change
`TARGET_delta_major_groove_width`: difference in major groove width (Å) calculated
from sugar–phosphate backbone atom geometry at the mutation-adjacent DNA base step.  
Sign: positive = wider, negative = narrower.

## Local Pairwise Distance Perturbation
`Δdij = d_ij^MUT − d_ij^WT`  
Computed for all interface residue–nucleotide pairs within 12 Å in WT structure.  
Evaluated in shells: 0–4 Å, 4–8 Å, 8–12 Å.

## Benchmark Definitions

| Benchmark | Definition | N | Complexes |
|---|---|---|---|
| A — Complex-Unseen | Test PDB absent from training by graph-component isolation | 26 | 12 |
| B — Strict <30% | Protein chain identity <30% to all training chains | 0 | 0 |
| C — Ultra-strict <25% | Protein chain identity <25% | 0 | 0 |

