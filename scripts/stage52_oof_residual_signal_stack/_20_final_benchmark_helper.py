"""
Helper module for building benchmark candidate matrix without importing 20_final_benchmark directly.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
BENCHMARK_N = 976

from src.models.stage35.feature_blocks import GRAPH_COLS, PHYSICOCHEMICAL_COLS, DYNAMICS_COLS


def build_benchmark_candidate_matrix_standalone(active_names):
    """Constructs the benchmark candidate correction matrix C_bm for active experts."""
    df_s41 = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    df_s47 = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    df_s44 = pd.read_csv(PROJECT_ROOT / "results" / "stage44" / "STAGE44_PREDICTIONS.csv")
    df_s39 = pd.read_csv(PROJECT_ROOT / "results" / "stage39" / "STAGE39_PREDICTIONS.csv")
    
    y_s41_bm = df_s41["y_stage41"].values.astype(np.float64)
    assert len(y_s41_bm) == BENCHMARK_N

    z48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    X_bm_A = z48["X_bm_A"].astype(np.float64)
    X_tr_A = z48["X_tr_A"].astype(np.float64)
    X_tr_quad = z48["X_tr_quad"].astype(np.float64)
    X_bm_quad = z48["X_bm_quad"].astype(np.float64)
    e41_tr = z48["e41_tr"].astype(np.float64)

    df_mcsm_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "mcsm_features_train.parquet")
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_mcsm_prot = df_mcsm_tr[prot_mask].copy().reset_index(drop=True)
    df_mcsm_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "mcsm_features_bench.parquet")
    y_true_tr = z48["y_true_tr"].astype(np.float64)

    chA = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_a_preds.npz", allow_pickle=True)
    p_A_bm = np.clip(chA['p_A_bench'].astype(np.float64) - np.mean(chA['p_A_oof'][prot_mask]), -1.0, 1.0)

    chB = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_b_preds.npz", allow_pickle=True)
    p_B_bm = np.clip(chB['p_B_bench'].astype(np.float64) - np.mean(chB['p_B_oof'][prot_mask]), -1.0, 1.0)

    corrections = {}

    X_geom_tr = np.nan_to_num(df_mcsm_prot[GRAPH_COLS].values.astype(np.float64), nan=0.0)
    X_geom_bm = np.nan_to_num(df_mcsm_bm[GRAPH_COLS].values.astype(np.float64), nan=0.0)
    m_geom = Ridge(alpha=10.0, random_state=42).fit(X_geom_tr, y_true_tr)
    corrections["expert_B"] = m_geom.predict(X_geom_bm) - y_s41_bm

    X_phys_tr = np.nan_to_num(df_mcsm_prot[PHYSICOCHEMICAL_COLS].values.astype(np.float64), nan=0.0)
    X_phys_bm = np.nan_to_num(df_mcsm_bm[PHYSICOCHEMICAL_COLS].values.astype(np.float64), nan=0.0)
    m_phys = Ridge(alpha=10.0, random_state=42).fit(X_phys_tr, y_true_tr)
    corrections["expert_C"] = m_phys.predict(X_phys_bm) - y_s41_bm

    corrections["expert_D"] = p_A_bm

    X_dyn_tr = np.nan_to_num(df_mcsm_prot[DYNAMICS_COLS].values.astype(np.float64), nan=0.0)
    X_dyn_bm = np.nan_to_num(df_mcsm_bm[DYNAMICS_COLS].values.astype(np.float64), nan=0.0)
    m_dyn = Ridge(alpha=10.0, random_state=42).fit(X_dyn_tr, y_true_tr)
    corrections["expert_E"] = m_dyn.predict(X_dyn_bm) - y_s41_bm

    corrections["expert_F"] = p_B_bm
    corrections["expert_G"] = df_s41["y_stage35"].values.astype(np.float64) - y_s41_bm
    corrections["expert_H"] = df_s41["y_stage36"].values.astype(np.float64) - y_s41_bm
    corrections["expert_I"] = df_s39["y_stage39"].values.astype(np.float64) - y_s41_bm
    corrections["expert_J"] = df_s41["correction_s40"].values.astype(np.float64)
    corrections["expert_K"] = df_s44["y_pda_mutpred_standalone"].values.astype(np.float64) - y_s41_bm

    cn_norm_bm = (X_bm_A[:, 0] - np.mean(X_tr_A[:, 0])) / (np.std(X_tr_A[:, 0]) + 1e-8)
    corrections["expert_L"] = 0.1 * cn_norm_bm

    m_lin = Ridge(alpha=10.0, random_state=42).fit(X_tr_A[:, :1], e41_tr)
    corrections["expert_M"] = m_lin.predict(X_bm_A[:, :1])

    m_quad = Ridge(alpha=100.0, random_state=42).fit(X_tr_quad, e41_tr)
    corrections["expert_N"] = m_quad.predict(X_bm_quad)

    C_bm = np.column_stack([corrections[name] for name in active_names])
    return C_bm, y_s41_bm, df_s41["y_true"].values.astype(np.float64), df_s47["y_stage47"].values.astype(np.float64), df_s41["complex_id"].values
