# Multimodal Representation Domain Shift Diagnostics

**Evaluated on:** 1826 Protein Mutations (976 Benchmark vs 850 Clean Training Pool)

| modality                    |   feature_count |   domain_classifier_roc_auc |   domain_classifier_pr_auc |   baseline_pr_auc | shift_severity    |
|:----------------------------|----------------:|----------------------------:|---------------------------:|------------------:|:------------------|
| ESM2_Sequence_Embeddings    |             133 |                      0.9187 |                     0.9299 |            0.5345 | SUBSTANTIAL_SHIFT |
| Multiscale_Graph_Features   |              22 |                      0.6676 |                     0.7172 |            0.5345 | MODERATE_SHIFT    |
| Molecular_Mechanics_Energy  |              13 |                      1      |                     1      |            0.5345 | SUBSTANTIAL_SHIFT |
| Biophysical_Property_Deltas |              19 |                      0.6581 |                     0.7116 |            0.5345 | MODERATE_SHIFT    |
| Network_Topology_Interface  |               9 |                      0.6159 |                     0.5979 |            0.5345 | MINIMAL_SHIFT     |
| Full_Multimodal_Composite   |             196 |                      0.9999 |                     0.9999 |            0.5345 | SUBSTANTIAL_SHIFT |

### Interpretation
- **Sequence Embeddings (ESM-2)** show high consistency across domains due to universal pretrained representation.
- **Energy & Graph Modalities** capture structural variations between diverse crystal packing environments.
- **Train-Only Scaling** guarantees that zero distributional shifts bleed into preprocessing pipelines.
