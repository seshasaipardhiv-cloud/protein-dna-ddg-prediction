"""
Stage 28 - Layer 1: Observation Graph & Replicate Registry
==========================================================
Constructs the bipartite observation graph:
    Mutation Nodes <--- Measurement Edges ---> Source / Assay Nodes
Maintains:
  - Strict benchmark PDB isolation (zero benchmark observations)
  - Repeated literature measurements per canonical mutation (y_ij)
  - Source, assay, and experimental condition metadata
  - Cross-validation split awareness (PDB GroupKFold)
  - Diagnostic holdout generators (leave-mutation-group-out, leave-source-out)
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

class ObservationGraph:
    """
    Bipartite observation graph representing repeated experimental measurements.
    Strictly filters out any observations belonging to the frozen benchmark PDB complexes.
    """
    def __init__(self, obs_df: pd.DataFrame, benchmark_pdbs: Optional[set] = None):
        self.raw_df = obs_df.copy()
        
        # Extract PDB ID if not present
        if 'pdb_id' not in self.raw_df.columns:
            self.raw_df['pdb_id'] = self.raw_df['canonical_mutation_key'].apply(
                lambda k: k.split('_')[1] if len(k.split('_')) > 1 else 'UNKNOWN'
            )
        self.raw_df['pdb_id'] = self.raw_df['pdb_id'].astype(str).str.upper().str.strip()

        # Strict benchmark isolation
        self.benchmark_pdbs = set(benchmark_pdbs) if benchmark_pdbs is not None else set()
        if len(self.benchmark_pdbs) > 0:
            is_bench = self.raw_df['pdb_id'].isin(self.benchmark_pdbs)
            self.train_obs_df = self.raw_df[~is_bench].copy().reset_index(drop=True)
            self.bench_obs_df = self.raw_df[is_bench].copy().reset_index(drop=True)
        else:
            self.train_obs_df = self.raw_df.copy().reset_index(drop=True)
            self.bench_obs_df = pd.DataFrame()

        # Clean targets
        label_col = 'raw_label' if 'raw_label' in self.train_obs_df.columns else 'raw_ddg'
        if label_col not in self.train_obs_df.columns:
            label_col = 'normalized_label' if 'normalized_label' in self.train_obs_df.columns else 'ddg'
        self.train_obs_df['y_observed'] = self.train_obs_df[label_col].astype(float)

        # Standardize source and assay
        src_col = 'source_id' if 'source_id' in self.train_obs_df.columns else 'source'
        assay_col = 'experimental_method' if 'experimental_method' in self.train_obs_df.columns else 'assay_type'
        self.train_obs_df['source'] = self.train_obs_df[src_col].fillna('UNKNOWN_SOURCE').astype(str)
        self.train_obs_df['assay'] = self.train_obs_df[assay_col].fillna('UNKNOWN_ASSAY').astype(str)

        # Extract vocabularies
        self.unique_sources = sorted(self.train_obs_df['source'].unique())
        self.unique_assays = sorted(self.train_obs_df['assay'].unique())
        self.source_to_idx = {s: i for i, s in enumerate(self.unique_sources)}
        self.assay_to_idx = {a: i for i, a in enumerate(self.unique_assays)}

        self.train_obs_df['source_idx'] = self.train_obs_df['source'].map(self.source_to_idx)
        self.train_obs_df['assay_idx'] = self.train_obs_df['assay'].map(self.assay_to_idx)

        # Group by mutation
        self._build_mutation_nodes()

    def _build_mutation_nodes(self):
        """Builds mutation-level records and grouping indices."""
        grouped = self.train_obs_df.groupby('canonical_mutation_key')
        
        self.mutation_keys = []
        self.mutation_pdbs = []
        self.mutation_obs_indices = []
        self.mutation_replicate_counts = []
        self.mutation_empirical_mean = []
        self.mutation_empirical_std = []

        for key, grp in grouped:
            self.mutation_keys.append(key)
            self.mutation_pdbs.append(grp['pdb_id'].iloc[0])
            self.mutation_obs_indices.append(grp.index.values)
            n = len(grp)
            self.mutation_replicate_counts.append(n)
            vals = grp['y_observed'].values
            self.mutation_empirical_mean.append(float(np.mean(vals)))
            self.mutation_empirical_std.append(float(np.std(vals, ddof=1)) if n >= 2 else 0.0)

        self.mutation_keys = np.array(self.mutation_keys)
        self.mutation_pdbs = np.array(self.mutation_pdbs)
        self.mutation_replicate_counts = np.array(self.mutation_replicate_counts)
        self.mutation_empirical_mean = np.array(self.mutation_empirical_mean, dtype=np.float32)
        self.mutation_empirical_std = np.array(self.mutation_empirical_std, dtype=np.float32)

        self.key_to_mut_idx = {k: i for i, k in enumerate(self.mutation_keys)}
        self.train_obs_df['mut_idx'] = self.train_obs_df['canonical_mutation_key'].map(self.key_to_mut_idx)

    @property
    def n_mutations(self) -> int:
        return len(self.mutation_keys)

    @property
    def n_observations(self) -> int:
        return len(self.train_obs_df)

    @property
    def n_sources(self) -> int:
        return len(self.unique_sources)

    @property
    def n_assays(self) -> int:
        return len(self.unique_assays)

    def get_repeated_mutations_mask(self, min_replicates: int = 2) -> np.ndarray:
        """Returns boolean mask over mutations that have at least min_replicates observations."""
        return self.mutation_replicate_counts >= min_replicates

    def get_replicate_summary(self) -> pd.DataFrame:
        """Computes summary statistics for repeated measurements."""
        is_rep = self.get_repeated_mutations_mask(2)
        records = []
        for i in np.where(is_rep)[0]:
            k = self.mutation_keys[i]
            p = self.mutation_pdbs[i]
            n = self.mutation_replicate_counts[i]
            m = self.mutation_empirical_mean[i]
            s = self.mutation_empirical_std[i]
            records.append({
                "canonical_mutation_key": k,
                "pdb_id": p,
                "n_observations": n,
                "empirical_mean": m,
                "empirical_std": s,
                "empirical_var": s ** 2
            })
        return pd.DataFrame(records)

    def get_fold_subgraph(self, val_pdbs: set) -> Tuple['ObservationGraph', 'ObservationGraph']:
        """
        Splits observation graph by PDB complex without cross-complex leakage.
        Returns (train_graph, val_graph).
        """
        tr_mask = ~self.train_obs_df['pdb_id'].isin(val_pdbs)
        val_mask = self.train_obs_df['pdb_id'].isin(val_pdbs)

        tr_sub = ObservationGraph(self.train_obs_df[tr_mask], benchmark_pdbs=val_pdbs)
        val_sub = ObservationGraph(self.train_obs_df[val_mask], benchmark_pdbs=set())
        return tr_sub, val_sub

    def get_leave_source_out_split(self, held_out_source: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Splits training observations by holding out a specific source."""
        is_held = (self.train_obs_df['source'] == held_out_source)
        return self.train_obs_df[~is_held].copy(), self.train_obs_df[is_held].copy()

    def get_leave_mutation_group_out_split(self, frac_holdout: float = 0.20, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Holds out complete mutation groups from observation training."""
        rng = np.random.RandomState(seed)
        n_muts = len(self.mutation_keys)
        n_hold = int(n_muts * frac_holdout)
        hold_mut_indices = set(rng.choice(n_muts, size=n_hold, replace=False))

        is_held = self.train_obs_df['mut_idx'].isin(hold_mut_indices)
        return self.train_obs_df[~is_held].copy(), self.train_obs_df[is_held].copy()
