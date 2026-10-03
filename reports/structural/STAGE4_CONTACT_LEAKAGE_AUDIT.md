# STAGE 4 — FEATURE PROVENANCE AND CONTACT-LOSS LEAKAGE AUDIT REPORT

## 1. Executive Summary & Audit Mandate
In Stage 3, an exceptionally high classification score of **F1 = 1.000** was reported for `mut_site_contact_loss`.
In strict compliance with Specification Section 2, a complete leakage audit was conducted to investigate
whether this result represented a genuine physical prediction or a mathematical target-alias tautology.

## 2. Audit Finding: Confirmation of Target-Alias Leakage
> [!CAUTION]
> **AUDIT VERDICT**: The reported Stage 3 `mut_site_contact_loss` F1 = 1.000 was an **exact target-alias tautology**.
> It does NOT represent a physical prediction breakthrough and must NOT be claimed as a scientific result.

### Mathematical Root Cause Analysis
1. **Tuple Key Construction in Contact Extraction**: In `scripts/structural/target_extractor.py`, protein contact pairs were keyed by:
   ```python
   p_key = (pres.get_parent().id, pres.id[1], pres.resname.strip().upper())
   ```
   Crucially, `p_key` included `pres.resname` (the amino acid name, e.g. `'ARG'` in WT and `'ALA'` in MUT).
2. **Set Difference Behavior**: Mutation-site contacts were computed via set subtraction:
   ```python
   targets['mut_site_contacts_lost'] = len(set(wt_mut_contacts) - set(mut_mut_contacts))
   ```
   Because the tuple keys contained different amino acid names (`'ARG'` vs `'ALA'`), the intersection was mathematically empty by definition:
   $$\text{set}(wt\_mut\_contacts) \cap \text{set}(mut\_mut\_contacts) = \emptyset$$
3. **Tautological Identity**: Consequently, for **100% of all 1,128 records** in the dataset:
   $$\boxed{\text{TARGET\_mut\_site\_contacts\_lost} \equiv \text{INPUT\_WT\_mut\_site\_contacts}}$$
   The binary label `TARGET_mut_site_loss_bin = (TARGET_mut_site_contacts_lost > 0)` was identically equal to `(INPUT_WT_mut_site_contacts > 0)`.
4. **Model Exploitation**: Because `INPUT_WT_mut_site_contacts` was provided as an input feature, the Random Forest model
   simply learned the identity threshold: `if INPUT_WT_mut_site_contacts > 0: predict 1, else 0`, yielding a trivial F1 = 1.000.

### Contingency Analysis Across Full Dataset (N = 1,128)

| `INPUT_WT_mut_site_contacts > 0` | `TARGET_mut_site_contacts_lost == 0` | `TARGET_mut_site_contacts_lost > 0` |
| :--- | :---: | :---: |
| **False (0 contacts in WT)** | **889** | **0** |
| **True (> 0 contacts in WT)** | **0** | **239** |

Zero off-diagonal elements exist across all 1,128 records (0 discordant entries).

---

## 3. Corrected Non-Leaky Baseline Evaluation
The tautological target was retired immediately. A genuine, non-leaky contact remodeling task was established:
predicting whether the complex undergoes net contact loss (`TARGET_delta_contacts < 0`) using strictly legal
WT structural and counterfactual mutation chemistry features (excluding direct target aliases).

| Metric | Stage 3 Original (Leaky Tautology) | Stage 4 Corrected (Net Contact Loss) |
| :--- | :---: | :---: |
| **Dev Precision** | 1.0000 | 0.6552 |
| **Dev Recall** | 1.0000 | 0.8261 |
| **Dev F1** | **1.0000** | **0.7308** |
| **Dev AUROC** | 1.0000 | **0.7814** |
| **Test F1** | 1.0000 | **0.6897** |
| **Test AUROC** | 1.0000 | **0.7250** |

---

## 4. Feature Provenance Summary
A total of 70 columns were audited and cataloged in `results/structural/stage4_feature_provenance.csv`:
- **WT_ONLY**: 11 columns (strictly legal at inference).
- **DERIVED_MUTATION_CHEMISTRY**: 17 columns (strictly legal at inference).
- **TARGET_DERIVED**: 20 columns (strictly forbidden at inference).

## 5. Scientific Policy for Stage 4
1. **Positional Contact Definition**: In Stage 4, contact edges are defined strictly by positional keys: `((chain_p, pos_p), (chain_d, pos_d))`,
   completely decoupling contact tracking from amino acid string names.
2. **Strict Inference Enforcement**: Automated assertions in all Stage 4 scripts verify that no `TARGET_*` or MUT-derived features enter inference.
3. **Scientific Reporting**: The corrected baseline (**Dev F1 = 0.731, AUROC = 0.781**) is adopted as the true reference.