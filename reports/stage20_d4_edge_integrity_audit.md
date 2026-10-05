# Stage 20: Forensic Technical Audit of Stage 19 D4 Edge Metrics

## 1. Executive Summary & Audit Verdict

In Stage 19, the prospective benchmark evaluation on Frozen Benchmark D4 reported:
- **AUROC = 0.9474**
- **AUPRC = 0.9947**

These metrics were presented under the heading *'Contact Remodeling Edge AUROC/AUPRC'*. A rigorous forensic audit conducted under Stage 20 reveals that **these metrics must be formally INVALIDATED as candidate-edge metrics** due to target definition conflation, extreme class prevalence, and single-sample negative sensitivity.

### Formal Verdict:
> **INVALIDATED AS CANDIDATE-EDGE METRICS.** The reported Stage 19 D4 metrics (AUROC=0.9474, AUPRC=0.9947) did **not** evaluate individual protein–DNA candidate contact edges ($E \in \mathcal{E}_{\text{cand}}$). Instead, they evaluated an **interface-level binary remodeling indicator** (`contacts_lost > 0`) across $N=20$ mutation events, where 19 of 20 events experienced contact loss (95.0% positive prevalence). The random-chance baseline AUPRC was 0.9500, and the AUROC had exactly $N_{\text{neg}} = 1$. These metrics cannot be used as proof of high-accuracy edge remodeling.

## 2. Comprehensive Audit Findings Across 8 Mandatory Criteria

| Audit ID | Criterion | Status | Technical Finding | Scientific Impact |
| :--- | :--- | :---: | :--- | :--- |
| `AUDIT_01_EDGE_SPLIT_LEAKAGE` | Candidate edges from same WT interface split across train/test | **PASSED** | In Stage 19 D4 evaluation, no candidate residue-nucleotide edges were split across train and test. Evaluation was performed strictly on 20 independent mutation pairs. | No edge-split leakage occurred. |
| `AUDIT_02_HOMOLOGY_LEAKAGE` | Homologous interfaces occurring across folds and benchmark sets | **WARNING_DOCUMENTED** | All 20 WT complexes in D4 (100.0%) have parent WT PDBs present in the expanded development pool. D4 tests prospective novel mutations on known complex scaffolds, not unseen protein families. | D4 is a mutation-held-out prospective benchmark, not an unseen-family benchmark. Family-grouped CV is required for family generalization. |
| `AUDIT_03_PLATT_CALIBRATION` | Platt calibration used any D4-derived information | **PASSED** | All classifier fitting and calibration in Stage 18 and Stage 19 used strictly development fold OOF predictions. Zero D4 labels or features were used. | No post-hoc calibration leakage. |
| `AUDIT_04_EDGE_PREVALENCE_MISMATCH` | Edge prevalence calculated correctly for candidate edges | **INVALIDATED** | Stage 19 labeled the metric as "Edge AUROC/AUPRC", but computed it on event-level `(contacts_lost > 0)` across 20 mutation pairs (95.0% prevalence), rather than evaluating true candidate residue-nucleotide edges. | INVALIDATES STAGE 19 EDGE LABEL: The metric is an interface-level event screening indicator, not an edge-level transition metric. |
| `AUDIT_05_AUPRC_BASELINE_INFLATION` | AUPRC baseline correctly interpreted relative to random chance | **INVALIDATED** | The reported AUPRC of 0.9947 is evaluated against an uncalibrated random-chance baseline of 0.9500 (19 positive out of 20). High AUPRC was primarily driven by extreme base rate prevalence. | INVALIDATES HIGH AUPRC CLAIM: Random guessing yields AUPRC=0.9500; excess gain over chance is only +0.0447. |
| `AUDIT_06_POST_MUTATION_EXPOSURE` | Candidate-edge generation accidentally exposes post-mutation info | **PASSED** | All candidate edges and input features are generated strictly from WT PDB atomic coordinates and mutation identity. Zero mutant coordinates were accessed. | WT-only causal inference boundary strictly maintained. |
| `AUDIT_07_PSEUDO_REPLICATION` | Multiple edges from one biological event create pseudo-replication | **PASSED** | Benchmark D4 contains exactly 20 independent biological mutation events (1 primary representative per event). No multi-edge pseudo-replication occurred in the D4 table. | Event-level independence preserved. |
| `AUDIT_08_EVENT_INDEPENDENCE` | D4 edge metrics are event-independent and statistically robust | **INVALIDATED** | Because D4 contains only 1 negative instance (N_neg=1, N_pos=19), AUROC=0.9474 (18/19) depends entirely on the relative ranking of that single non-remodeled complex. | INVALIDATES METRIC STATISTICAL POWER: Single-sample variance is extreme; cannot support generalized edge claims. |

## 3. Detailed Technical Analysis

### 3.1 Conflation of Interface-Level and Edge-Level Predictions
In Stage 17/18, true edge-level models operated on candidate residue-nucleotide pairs $(r_i, n_j) \in \mathcal{E}_{\text{cand}}$. In `scripts/stage19/011_D4_evaluation.py`, however, the evaluation code evaluated:
```python
y_loss_true = (df_d4['contacts_lost'] > 0).astype(int).values
auc_loss_l1 = roc_auc_score(y_loss_true, l1_p_rem)
prc_loss_l1 = average_precision_score(y_loss_true, l1_p_rem)
```
Where `l1_p_rem` is `clf_rem_l1.predict_proba(X_d4)[:, 1]`, the extensive-margin probability of the overall interface undergoing *any* contact remodeling. This was an interface-level event classification across $N=20$ events, but mislabeled in the summary tables as an edge-level metric.

### 3.2 The 95% Base Prevalence Artifact in AUPRC
In Benchmark D4 ($N=20$), 19 complexes experienced contact remodeling while only 1 did not:
- Positive instances ($N_{\text{pos}}$): 19
- Negative instances ($N_{\text{neg}}$): 1
- Positive prevalence ($\pi$): $19 / 20 = 0.9500$

For any binary classifier evaluated by AUPRC (Average Precision), the expected baseline for an uninformative random guesser is:
$$\mathbb{E}[\text{AUPRC}_{\text{random}}] = \pi = 0.9500$$
The reported AUPRC of 0.9947 represents an absolute excess of only $+0.0447$ above random chance. Interpreting 0.9947 as near-perfect discrimination was scientifically unjustified.

### 3.3 Extreme Small-Sample Sensitivity in AUROC ($N_{\text{neg}} = 1$)
Under the Mann-Whitney $U$ formulation, the AUROC with a single negative observation is:
$$\text{AUROC} = \frac{1}{N_{\text{pos}} \cdot 1} \sum_{i=1}^{19} \mathbb{I}(\hat{y}_{\text{pos}, i} > \hat{y}_{\text{neg}}) = \frac{\text{Rank}(\hat{y}_{\text{neg}}) - 1}{19}$$
Since the single negative complex was ranked second lowest in predicted remodeling probability (Rank 2), $\text{AUROC} = \frac{18}{19} \approx 0.9474$. If that single observation had been assigned a slightly higher risk probability, the AUROC would collapse drastically. The metric lacks statistical power.

### 3.4 Benchmark D4 Topology: Mutation-Held-Out, Not Family-Held-Out
The audit confirmed that all 20 WT complexes in D4 share parent PDB structures with the expanded development dataset (e.g. 1NK0, 3NCI, 3SM4, etc.). While D4 enforces strict mutation-held-out prospective validation (novel mutations never seen during training), it does **not** evaluate generalization across unseen protein families. Therefore, **Family-Grouped Cross-Validation remains the primary stress test for biological generalization** in Stage 20.

## 4. Governance Decisions for Stage 20 ViT Evaluation

1. **Invalidation:** The Stage 19 D4 edge metrics are officially invalidated for edge-level claims and reclassified as event-level remodeling screening metrics.
2. **Benchmark D4 Immutability:** Benchmark D4 manifest (`data/structural/frozen_benchmark_D4_manifest.csv`) is permanently frozen and untouched. Its SHA-256 hash `4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c` remains verified.
3. **Stage 20 ViT Benchmarking Protocol:**
   - Continuous geometry (8 Å internal deformation and Kabsch C$\alpha$ displacement) serves as the primary benchmark target.
   - Edge transitions (contact loss, contact gain) will be evaluated on true candidate contact graphs with explicit random-chance baselines reported.
   - Promotion decisions will strictly depend on Family-Grouped Cross-Validation performance and prospective D4 continuous geometric generalization.
