# PDA-MutPred Publication Citation & Metadata

## Primary Publication Details

- **Exact Title:** PDA-MutPred: Reliable prediction of binding affinity change upon mutation in protein-DNA complexes
- **Authors:** K. Harini (Harini Kannan), N. Yasuo (Nobuaki Yasuo), Masakazu Sekijima, and M. Michael Gromiha
- **Journal:** International Journal of Biological Macromolecules
- **Volume / Article Number:** Volume 373, Article 153205
- **Publication Date:** June 25, 2026 (Online ahead of print / June 2026 issue)
- **DOI:** [10.1016/j.ijbiomac.2026.153205](https://doi.org/10.1016/j.ijbiomac.2026.153205)
- **PMID:** 42349588
- **Affiliations:**
  1. Protein Bioinformatics Lab, Department of Biotechnology, Indian Institute of Technology (IIT) Madras, Chennai 600036, Tamil Nadu, India.
  2. Department of Computer Science, School of Computing, Tokyo Institute of Technology, Yokohama, Kanagawa 226-8501, Japan.
- **Supplementary Information / Web Server:** [https://web.iitm.ac.in/bioinfo2/pdamutpred/](https://web.iitm.ac.in/bioinfo2/pdamutpred/)

---

## Abstract Summary

Understanding the impact of amino acid mutations on protein-DNA binding affinity is vital for dissecting gene regulation, transcription mechanisms, and disease-causing pathogenic mutations. In this study, the authors developed **PDA-MutPred**, a machine learning approach to predict the binding affinity change ($\Delta\Delta G$) upon single amino acid mutations in protein-DNA complexes. 

Using a compiled benchmark of 1,169 mutations across 256 protein-DNA complexes curated from the ProNAB database, the authors integrated:
1. Interface atomic contacts and van der Waals interactions
2. Side-chain hydrogen bonding
3. Residue physicochemical properties
4. Protein unfolding free energy changes ($\Delta\Delta G_{fold}$)
5. Residue interaction network metrics (closeness centrality)

The model achieved an average correlation ($) of 0.69 and a Mean Absolute Error (MAE) of 0.73 kcal/mol in 10-fold cross-validation, and an independent blind test correlation of 0.65 (MAE: 0.60 kcal/mol) on 100 unseen mutations.
