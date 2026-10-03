# STAGE 8 REPOSITORY CLEANUP INVENTORY

**Date:** October 2026  
**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Status:** Complete Repository Audit  

---

## 1. Executive Summary of Audit

A comprehensive audit of the repository was performed across all directories to identify and isolate active structural-prediction code, data, and models from obsolete $\Delta\Delta G$-focused code and historical artifacts.

The repository previously housed a single-point mutation binding free energy ($\Delta\Delta G$) prediction system (with 976/93 SST=1444 benchmark). In Stages 2–7, the scientific objective was permanently pivoted to predicting physical **structural perturbations** ($\Delta\text{Contacts}$, $\Delta\text{HBonds}$, contact-loss/gain, deformation, DNA groove changes) directly from WT protein–DNA 3D structure and mutation identity.

All obsolete $\Delta\Delta G$ scripts, training pipelines, model checkpoints, prediction tables, and tests have been verified to be safely represented in Git history (`43c3e3763` and prior). Therefore, removing them from the active working tree eliminates confusion, prevents target leakage or accidental imports, and establishes a clean, self-contained structural codebase.

---

## 2. Inventory by Category

| Path | Type | Purpose | Structural Project? | Obsolete? | Proposed Action | Rationale |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `.gitignore` | Config | Environment dependencies & git ignore | Yes | No | KEEP | Critical environment configuration |
| `README.md` | Markdown | Project root documentation | Yes | Yes | REPLACE | Modernize to reflect structural perturbation project only |
| `requirements.txt` | Config | Environment dependencies & git ignore | Yes | No | KEEP | Critical environment configuration |
| `run_stage74_pipeline.py` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `run_stage75_pipeline.py` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `run_stage76_pipeline.py` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `run_stage77_pipeline.py` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `run_stage78_pipeline.py` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `scratch_stage79_prompt.txt` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `stage79_full_prompt.txt` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `stage79_prompt_full.txt` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `stage79_prompt_untruncated.txt` | Python / Text | Obsolete $\Delta\Delta G$ pipeline runner or prompt dump | No | Yes | DELETE | Historical $\Delta\Delta G$ runner, safe in Git history |
| `scripts/structural/` | Directory (87 scripts) | Core structural perturbation prediction pipelines (00–86) | Yes | No | KEEP | Primary active codebase for Stages 3–8 |
| `scripts/structural/target_extractor.py` | Python Module | Extraction engine for atomic & interface structural targets | Yes | No | KEEP | Shared target calculation engine |
| `scripts/audit_mutant_structure_quality.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/build_expanded_dataset.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/cache_all_voxels.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/cache_multibox_voxels.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/cluster_pdb_sequences.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/compute_final_subgroups_and_calibration.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/download_and_verify_pdbs.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/freeze_and_hash_baseline.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/freeze_baseline.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/generate_dataset_overlap_report.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/generate_final_10_figures.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/generate_publication_figures.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/generate_refined_benchmark_figures.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/parse_pronab_search.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/predict_single_mutation.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/refine_mutant_structures.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_automated_pipeline.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_cnn_pipeline.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_final_mutation_system.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_forensic_audit.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_full_comparison_experiment.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_full_model_family_benchmark.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_grand_benchmark.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_modular_benchmarks.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/run_refined_structure_benchmark.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/test_refinement.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/validate_dataset.py` | Python Script | Old $\Delta\Delta G$ benchmark / voxel / execution script | No | Yes | DELETE | Obsolete $\Delta\Delta G$ pipeline script, safe in Git |
| `scripts/__pycache__` | Cache | Python compiled bytecode | No | Yes | DELETE | Temporary cache |
| `scripts/stage100/` | Directory (27 files) | Old $\Delta\Delta G$ stage scripts (stage100) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage101/` | Directory (7 files) | Old $\Delta\Delta G$ stage scripts (stage101) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage102/` | Directory (7 files) | Old $\Delta\Delta G$ stage scripts (stage102) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage103/` | Directory (7 files) | Old $\Delta\Delta G$ stage scripts (stage103) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage104/` | Directory (7 files) | Old $\Delta\Delta G$ stage scripts (stage104) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage105/` | Directory (4 files) | Old $\Delta\Delta G$ stage scripts (stage105) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage106/` | Directory (4 files) | Old $\Delta\Delta G$ stage scripts (stage106) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage107/` | Directory (5 files) | Old $\Delta\Delta G$ stage scripts (stage107) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage108/` | Directory (6 files) | Old $\Delta\Delta G$ stage scripts (stage108) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage109/` | Directory (5 files) | Old $\Delta\Delta G$ stage scripts (stage109) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage110/` | Directory (6 files) | Old $\Delta\Delta G$ stage scripts (stage110) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage111/` | Directory (4 files) | Old $\Delta\Delta G$ stage scripts (stage111) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage112/` | Directory (3 files) | Old $\Delta\Delta G$ stage scripts (stage112) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage40_complex_calibrated_transport/` | Directory (1 files) | Old $\Delta\Delta G$ stage scripts (stage40_complex_calibrated_transport) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage71_teacher_oracle_breakthrough/` | Directory (23 files) | Old $\Delta\Delta G$ stage scripts (stage71_teacher_oracle_breakthrough) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage72_tail_operator_breakthrough/` | Directory (25 files) | Old $\Delta\Delta G$ stage scripts (stage72_tail_operator_breakthrough) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage73_extreme_event_energy_field/` | Directory (24 files) | Old $\Delta\Delta G$ stage scripts (stage73_extreme_event_energy_field) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage74_transductive_relative_error_field/` | Directory (25 files) | Old $\Delta\Delta G$ stage scripts (stage74_transductive_relative_error_field) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage75_mechanism_conditional_residual_field/` | Directory (25 files) | Old $\Delta\Delta G$ stage scripts (stage75_mechanism_conditional_residual_field) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage76_counterfactual_mechanism_graph/` | Directory (26 files) | Old $\Delta\Delta G$ stage scripts (stage76_counterfactual_mechanism_graph) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage77_structural_ensemble_breakthrough/` | Directory (25 files) | Old $\Delta\Delta G$ stage scripts (stage77_structural_ensemble_breakthrough) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage78_clean_room/` | Directory (15 files) | Old $\Delta\Delta G$ stage scripts (stage78_clean_room) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage79_full_pool/` | Directory (21 files) | Old $\Delta\Delta G$ stage scripts (stage79_full_pool) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage80/` | Directory (14 files) | Old $\Delta\Delta G$ stage scripts (stage80) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage81/` | Directory (14 files) | Old $\Delta\Delta G$ stage scripts (stage81) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage82/` | Directory (15 files) | Old $\Delta\Delta G$ stage scripts (stage82) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage83/` | Directory (16 files) | Old $\Delta\Delta G$ stage scripts (stage83) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage84/` | Directory (20 files) | Old $\Delta\Delta G$ stage scripts (stage84) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage85/` | Directory (20 files) | Old $\Delta\Delta G$ stage scripts (stage85) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage86/` | Directory (11 files) | Old $\Delta\Delta G$ stage scripts (stage86) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage87/` | Directory (8 files) | Old $\Delta\Delta G$ stage scripts (stage87) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage88/` | Directory (10 files) | Old $\Delta\Delta G$ stage scripts (stage88) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage89/` | Directory (6 files) | Old $\Delta\Delta G$ stage scripts (stage89) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage90/` | Directory (2 files) | Old $\Delta\Delta G$ stage scripts (stage90) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage91/` | Directory (3 files) | Old $\Delta\Delta G$ stage scripts (stage91) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage92/` | Directory (1 files) | Old $\Delta\Delta G$ stage scripts (stage92) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage93/` | Directory (9 files) | Old $\Delta\Delta G$ stage scripts (stage93) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage94/` | Directory (20 files) | Old $\Delta\Delta G$ stage scripts (stage94) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage95/` | Directory (19 files) | Old $\Delta\Delta G$ stage scripts (stage95) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage96/` | Directory (22 files) | Old $\Delta\Delta G$ stage scripts (stage96) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage97/` | Directory (22 files) | Old $\Delta\Delta G$ stage scripts (stage97) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage98/` | Directory (20 files) | Old $\Delta\Delta G$ stage scripts (stage98) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `scripts/stage99/` | Directory (24 files) | Old $\Delta\Delta G$ stage scripts (stage99) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ stage code, safe in Git |
| `results/structural/` | Directory (54 files) | Structural predictions & metrics (Stages 3–7) | Yes | No | KEEP | Primary structural evaluation data; organize into stage folders |
| `results/audit/` | Directory (1 files) | Old $\Delta\Delta G$ stage output / prediction tables (audit) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/cnn/` | Directory (27 files) | Old $\Delta\Delta G$ stage output / prediction tables (cnn) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/expanded_dataset/` | Directory (6 files) | Old $\Delta\Delta G$ stage output / prediction tables (expanded_dataset) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/final_benchmark/` | Directory (27 files) | Old $\Delta\Delta G$ stage output / prediction tables (final_benchmark) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/frozen_baseline/` | Directory (6 files) | Old $\Delta\Delta G$ stage output / prediction tables (frozen_baseline) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/reproduction/` | Directory (16 files) | Old $\Delta\Delta G$ stage output / prediction tables (reproduction) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage100/` | Directory (34 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage100) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage101/` | Directory (22 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage101) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage102/` | Directory (15 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage102) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage103/` | Directory (15 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage103) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage104/` | Directory (14 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage104) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage105/` | Directory (12 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage105) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage106/` | Directory (8 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage106) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage107/` | Directory (9 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage107) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage108/` | Directory (14 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage108) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage109/` | Directory (11 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage109) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage110/` | Directory (13 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage110) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage111/` | Directory (15 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage111) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage42/` | Directory (1 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage42) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage60/` | Directory (2 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage60) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage66/` | Directory (1 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage66) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage70/` | Directory (3 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage70) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage71/` | Directory (40 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage71) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage72/` | Directory (43 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage72) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage73/` | Directory (43 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage73) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage74/` | Directory (56 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage74) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage75/` | Directory (62 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage75) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage76/` | Directory (56 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage76) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage77/` | Directory (49 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage77) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage78/` | Directory (25 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage78) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage79/` | Directory (26 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage79) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage80/` | Directory (22 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage80) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage81/` | Directory (21 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage81) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage82/` | Directory (20 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage82) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage83/` | Directory (23 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage83) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage84/` | Directory (42 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage84) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage85/` | Directory (23 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage85) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage86/` | Directory (24 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage86) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage87/` | Directory (26 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage87) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage88/` | Directory (31 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage88) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage89/` | Directory (17 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage89) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage90/` | Directory (9 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage90) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage91/` | Directory (1 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage91) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage92/` | Directory (1 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage92) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage93/` | Directory (12 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage93) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage94/` | Directory (32 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage94) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage95/` | Directory (28 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage95) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage96/` | Directory (26 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage96) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage97/` | Directory (27 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage97) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage98/` | Directory (25 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage98) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/stage99/` | Directory (29 files) | Old $\Delta\Delta G$ stage output / prediction tables (stage99) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `results/unified_2026/` | Directory (18 files) | Old $\Delta\Delta G$ stage output / prediction tables (unified_2026) | No | Yes | DELETE | Historical $\Delta\Delta G$ results, safe in Git |
| `reports/stage6_ablation_table.csv` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage6_displacement_diagnostics.md` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage6_final_metrics.csv` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage6_preflight_audit.md` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage6_report.md` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage7_ablation_table.csv` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage7_bootstrap.csv` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage7_final_metrics.csv` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage7_per_complex.csv` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage7_report.md` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/stage7_stage6_reconciliation.md` | Markdown / CSV | Structural Stage 6/7 final metrics & reports | Yes | No | KEEP | Primary structural reports; organize into stage subfolders |
| `reports/figures/` | Directory (16 PNGs) | Structural evaluation figures (ROC, Pred vs Actual) | Yes | No | KEEP | Primary visual figures; organize into `figures/final/` |
| `reports/structural/` | Directory (33 reports/txt) | Structural dataset audits, benchmarks, and stage reports | Yes | No | KEEP | Comprehensive provenance for Stages 2–5 |
| `src/__pycache__` | Cache | Python compiled bytecode | No | Yes | DELETE | Temporary cache |
| `src/evaluation/` | Directory (6 files) | Old 3D CNN / $\Delta\Delta G$ fusion architectures | No | Yes | DELETE | Obsolete neural $\Delta\Delta G$ models, safe in Git |
| `src/models/` | Directory (513 files) | Old 3D CNN / $\Delta\Delta G$ fusion architectures | No | Yes | DELETE | Obsolete neural $\Delta\Delta G$ models, safe in Git |
| `src/preprocessing/` | Directory (26 files) | Legacy voxel & RNA feature extraction routines | No | Yes | ARCHIVE | Retain copy in archive if needed for reference |
| `src/training/` | Directory (8 files) | Old 3D CNN / $\Delta\Delta G$ fusion architectures | No | Yes | DELETE | Obsolete neural $\Delta\Delta G$ models, safe in Git |
| `configs/cnn_config.json` | JSON / YAML | Old 3D CNN $\Delta\Delta G$ training configuration | No | Yes | DELETE | Obsolete $\Delta\Delta G$ configuration |
| `configs/cnn_config.yaml` | JSON / YAML | Old 3D CNN $\Delta\Delta G$ training configuration | No | Yes | DELETE | Obsolete $\Delta\Delta G$ configuration |
| `tests/__pycache__/` | Directory (22 files) | Old $\Delta\Delta G$ stage tests (__pycache__) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage18/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage18) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage19/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage19) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage20/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage20) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage21/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage21) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage22/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage22) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage23/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage23) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage24/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage24) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage25/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage25) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage26/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage26) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage27/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage27) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage28/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage28) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage28_ref/` | Directory (0 files) | Old $\Delta\Delta G$ stage tests (stage28_ref) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage29/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage29) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage30/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage30) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage31/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage31) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage32/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage32) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage33/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage33) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage34/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage34) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage35/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage35) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage36/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage36) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage38/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage38) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage39/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage39) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage40/` | Directory (3 files) | Old $\Delta\Delta G$ stage tests (stage40) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage41/` | Directory (3 files) | Old $\Delta\Delta G$ stage tests (stage41) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage42/` | Directory (4 files) | Old $\Delta\Delta G$ stage tests (stage42) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage43/` | Directory (0 files) | Old $\Delta\Delta G$ stage tests (stage43) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage44/` | Directory (6 files) | Old $\Delta\Delta G$ stage tests (stage44) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage45/` | Directory (4 files) | Old $\Delta\Delta G$ stage tests (stage45) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage46/` | Directory (4 files) | Old $\Delta\Delta G$ stage tests (stage46) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/stage47/` | Directory (2 files) | Old $\Delta\Delta G$ stage tests (stage47) | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_rotational_invariance.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage10_5_noise_ceiling.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage10_residual_engine.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage11_hybrid_latent.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage12_champion_router.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage13_structural_recovery.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage14_thermodynamic_recovery.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage15_transfer_reproduction.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage16_outlier_engine.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage17_residual_transfer.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage1_1_reconciliation.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage1_unified_2026.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage2_1_model_readiness.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage2_multimodal.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage3_joint.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage4_high_r2.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage5_recovery.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage6_r2_recovery.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage7_dynamic.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage8_selective.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_stage9_latent_ddg.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `tests/test_target_harmonization.py` | Python Test | Old $\Delta\Delta G$ regression test | No | Yes | DELETE | Obsolete $\Delta\Delta G$ tests, safe in Git |
| `data/structural/` | Directory (28 files) | Clean master tables, splits, graph nodes/edges, features | Yes | No | KEEP | Core structural perturbation dataset |
| `data/raw/pdb/` | Directory | Original wild-type experimental PDB crystal structures | Yes | No | KEEP | Source 3D coordinates for structural perturbation extraction |
| `data/processed/structures/` | Directory | Modeled/relaxed mutant 3D structures | Yes | No | KEEP | Mutant 3D coordinates for ground-truth calculation |
| `data/unified_2026/` | Directory | Mutation registries and sequence cluster tables | Yes | No | KEEP | Grounding registry for all 2,276 mutations |
| `data/stage78_secure_benchmark/` | Directory | Old 976/93 $\Delta\Delta G$ blind benchmark features | No | Yes | DELETE | Obsolete $\Delta\Delta G$ benchmark data |
| `data/stage78_secure_benchmark_labels/` | Directory | Old 976/93 $\Delta\Delta G$ blind benchmark labels | No | Yes | DELETE | Obsolete $\Delta\Delta G$ benchmark data |
| `data/shared_stage_assets/` | Directory | Old $\Delta\Delta G$ pipeline intermediate artifacts | No | Yes | DELETE | Obsolete $\Delta\Delta G$ artifacts |
| `data/temp/` | Directory | Temporary downloaded files | No | Yes | DELETE | Temporary scratch data |
| `data/expanded/` | Directory | Old expanded $\Delta\Delta G$ dataset files | No | Yes | DELETE | Superseded by structural registry |
| `external/mmseqs/` | Binaries & matrices | MMseqs2 clustering tool for structural sequence splits | Yes | No | KEEP | Used to compute 30% sequence identity clusters |
| `papers/` | Markdown | Citations and literature audits | Yes | No | KEEP | Traceability for literature benchmarking |

---

## 3. Preservation & Reproducibility Safeguards

The following core assets are strictly preserved to ensure complete, independent end-to-end reproducibility of Stages 4, 5, 6, and 7:
1. **Pipelines:** `scripts/structural/00_environment_audit.py` through `86_stage7_final_evaluation.py`.
2. **Data & Master Tables:** `data/structural/structural_ml_master_stage5.parquet`, `stage6_multiscale_features.parquet`, `stage6_decomposed_targets.parquet`, `structural_splits.parquet`, `structural_experimental_benchmark.parquet`.
3. **Results & Metrics:** `results/structural/` (all stage predictions and metrics) and `reports/` (all bootstrap distributions, per-complex slices, and evaluation tables).
4. **Structural Coordinates:** `data/raw/` and `data/processed/structures/` for 3D coordinate ground truth.
5. **Sequence Clustering:** `external/mmseqs/` for leakage-free 30% sequence homology splitting.