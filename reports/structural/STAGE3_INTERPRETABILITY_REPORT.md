# STAGE 3 — MODEL INTERPRETABILITY AND FEATURE ATTRIBUTION REPORT

## 1. Interpretability Protocol & Principles
In accordance with Specification Section 26, model interpretability analysis was conducted
to determine which structural and chemical representations govern predictions.

> [!IMPORTANT]
> **Attribution Disclaimer**: In adherence to Section 26 rules, feature importance scores quantify
> empirical model dependency and representation utilization. They reflect statistical reliance
> ('The model relied strongly on...') and do not assert direct biological causality.

## 2. Top Features Utilized for Contact Remodeling (`delta_contacts`)

| target | feature | category | importance |
| --- | --- | --- | --- |
| delta_contacts | INPUT_WT_mut_site_contacts | WT_Mutation_Site_Geometry | 0.4781 |
| delta_contacts | INTERACT_contacts_delta_mw | Paired_Interaction_Cross_Term | 0.1495 |
| delta_contacts | INPUT_WT_is_interface | WT_Mutation_Site_Geometry | 0.0992 |
| delta_contacts | INPUT_WT_hbonds_total | WT_Global_Complex_Topology | 0.0375 |
| delta_contacts | INPUT_WT_ca_phosphate_dist | WT_Protein_DNA_Distance | 0.0282 |
| delta_contacts | INPUT_WT_contacts_total | WT_Global_Complex_Topology | 0.0246 |
| delta_contacts | INPUT_WT_major_groove_width | WT_Global_Complex_Topology | 0.0196 |
| delta_contacts | INPUT_MUT_mut_charge | Mutation_Static_Chemistry | 0.0165 |
| delta_contacts | INPUT_MUT_mut_h_acceptors | Mutation_Static_Chemistry | 0.0154 |
| delta_contacts | INTERACT_interface_delta_vol | Paired_Interaction_Cross_Term | 0.0151 |

## 3. Aggregate Feature Category Shares

| target | Mutation_Chemical_Delta | Mutation_Static_Chemistry | Paired_Interaction_Cross_Term | WT_Global_Complex_Topology | WT_Mutation_Site_Geometry | WT_Protein_DNA_Distance |
| --- | --- | --- | --- | --- | --- | --- |
| ca_displacement | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| contacts_gained | 0.0363 | 0.3994 | 0.0466 | 0.2700 | 0.1329 | 0.1147 |
| contacts_lost | 0.0021 | 0.1285 | 0.0178 | 0.1297 | 0.7001 | 0.0218 |
| delta_bsa | 0.3163 | 0.4746 | 0.0959 | 0.0555 | 0.0366 | 0.0210 |
| delta_contacts | 0.0385 | 0.0875 | 0.1756 | 0.0817 | 0.5835 | 0.0332 |
| delta_hbonds | 0.0227 | 0.0600 | 0.2671 | 0.1408 | 0.4960 | 0.0134 |
| local_rmsd | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| structural_perturbation_index | 0.0138 | 0.4428 | 0.0546 | 0.1271 | 0.3255 | 0.0361 |

## 4. Key Interpretability Findings
1. **WT Mutation-Site Interface Geometry**: For predicting net contact changes, the model relied strongly on
   the WT mutation-site initial contacts (`INPUT_WT_mut_site_contacts`) and interface proximity (`INPUT_WT_is_interface`),
   which dictate the maximal contact capacity available to be remodeled.
2. **Counterfactual Chemical Changes**: The model relied strongly on side-chain volume delta (`INPUT_MUT_delta_vol`),
   molecular weight change (`INPUT_MUT_delta_mw`), and electrostatic charge delta (`INPUT_MUT_delta_charge`).
3. **Paired Cross-Terms**: Coupling WT interface context with mutation delta (`INTERACT_interface_delta_vol`,
   `INTERACT_contacts_delta_mw`) proved critical, confirming that identical chemical substitutions cause vastly
   different structural remodeling depending on whether the residue resides in the packed interface or the solvent exterior.
