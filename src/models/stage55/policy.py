"""
Stage 55: Decision Policies, Operator Hierarchies, and Analogue Consensus
Implements:
  - Conservative Expected-Utility Policy with abstention: a*(x)
  - Split-conformal utility gate: LCB_U(x, a) > 0
  - Two-policy consensus (Expected Utility + Improvement Probability)
  - 6-Level Hierarchical Mutation Operator Empirical Bayes Prior
  - Cross-complex analogue success model (target-free neighbour validation)
  - Selective active-budget filtering
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


# Amino acid classification tables for 6-level hierarchy
AA_CHEM_CLASS = {
    'A': 'hydrophobic', 'V': 'hydrophobic', 'I': 'hydrophobic', 'L': 'hydrophobic',
    'M': 'hydrophobic', 'F': 'aromatic',    'W': 'aromatic',    'Y': 'aromatic',
    'S': 'polar',       'T': 'polar',       'N': 'polar',       'Q': 'polar',
    'C': 'special',     'G': 'special',     'P': 'special',
    'R': 'basic',       'K': 'basic',       'H': 'basic',
    'D': 'acidic',      'E': 'acidic'
}

AA_CHARGE = {
    'R': 1, 'K': 1, 'H': 1,
    'D': -1, 'E': -1,
    'A': 0, 'V': 0, 'I': 0, 'L': 0, 'M': 0, 'F': 0, 'W': 0, 'Y': 0,
    'S': 0, 'T': 0, 'N': 0, 'Q': 0, 'C': 0, 'G': 0, 'P': 0
}

AA_HYDRO_KD = {
    'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5, 'M': 1.9, 'A': 1.8,
    'G': -0.4, 'T': -0.7, 'S': -0.8, 'W': -0.9, 'Y': -1.3, 'P': -1.6,
    'H': -3.2, 'E': -3.5, 'Q': -3.5, 'D': -3.5, 'N': -3.5, 'K': -3.9, 'R': -4.5
}


def get_charge_dir(wt: str, mut: str) -> str:
    dq = AA_CHARGE.get(mut, 0) - AA_CHARGE.get(wt, 0)
    if dq > 0:
        return "charge_inc"
    elif dq < 0:
        return "charge_dec"
    return "charge_neu"


def get_hydro_dir(wt: str, mut: str) -> str:
    dh = AA_HYDRO_KD.get(mut, 0.0) - AA_HYDRO_KD.get(wt, 0.0)
    if dh > 1.0:
        return "hydro_inc"
    elif dh < -1.0:
        return "hydro_dec"
    return "hydro_neu"


class HierarchicalOperatorPolicy:
    """6-Level Hierarchical Operator Empirical Bayes Prior with partial pooling.
    Level 1: Exact WT -> MUT
    Level 2: Class transformation (e.g. basic -> hydrophobic)
    Level 3: Charge direction (charge_inc / charge_dec / charge_neu)
    Level 4: Hydrophobicity direction (hydro_inc / hydro_dec / hydro_neu)
    Level 5: Broad WT family
    Level 6: Global residual mean
    """

    def __init__(self, tau: float = 10.0, min_mutations: int = 10, min_complexes: int = 5):
        self.tau = tau
        self.min_mutations = min_mutations
        self.min_complexes = min_complexes
        self.priors = {}
        self.global_mean = 0.0

    def fit(self, wt_list: List[str], mut_list: List[str], cids_list: List[str], e_list: np.ndarray):
        e_arr = np.asarray(e_list, dtype=np.float64)
        self.global_mean = float(np.mean(e_arr))

        # Build groups at all 6 levels
        records = []
        for w, m, cid, val in zip(wt_list, mut_list, cids_list, e_arr):
            lvl1 = f"{w}->{m}"
            lvl2 = f"{AA_CHEM_CLASS.get(w, 'unk')}->{AA_CHEM_CLASS.get(m, 'unk')}"
            lvl3 = get_charge_dir(w, m)
            lvl4 = get_hydro_dir(w, m)
            lvl5 = AA_CHEM_CLASS.get(w, 'unk')
            records.append({
                "lvl1": lvl1, "lvl2": lvl2, "lvl3": lvl3, "lvl4": lvl4, "lvl5": lvl5,
                "cid": cid, "val": val
            })

        import pandas as pd
        df = pd.DataFrame(records)

        # Level 5
        l5_stats = {}
        for g, sub in df.groupby("lvl5"):
            n = len(sub)
            n_c = sub["cid"].nunique()
            m = float(sub["val"].mean())
            lam = n / (n + self.tau)
            shrunk = lam * m + (1.0 - lam) * self.global_mean
            l5_stats[g] = {"shrunk": shrunk, "n": n, "n_c": n_c}

        # Level 4
        l4_stats = {}
        for g, sub in df.groupby("lvl4"):
            n = len(sub)
            n_c = sub["cid"].nunique()
            m = float(sub["val"].mean())
            lam = n / (n + self.tau)
            shrunk = lam * m + (1.0 - lam) * self.global_mean
            l4_stats[g] = {"shrunk": shrunk, "n": n, "n_c": n_c}

        # Level 3
        l3_stats = {}
        for g, sub in df.groupby("lvl3"):
            n = len(sub)
            n_c = sub["cid"].nunique()
            m = float(sub["val"].mean())
            lam = n / (n + self.tau)
            shrunk = lam * m + (1.0 - lam) * self.global_mean
            l3_stats[g] = {"shrunk": shrunk, "n": n, "n_c": n_c}

        # Level 2
        l2_stats = {}
        for g, sub in df.groupby("lvl2"):
            n = len(sub)
            n_c = sub["cid"].nunique()
            m = float(sub["val"].mean())
            lam = n / (n + self.tau)
            parent = l5_stats.get(g.split("->")[0], {}).get("shrunk", self.global_mean)
            shrunk = lam * m + (1.0 - lam) * parent
            l2_stats[g] = {"shrunk": shrunk, "n": n, "n_c": n_c}

        # Level 1 (Exact Operator)
        l1_stats = {}
        for g, sub in df.groupby("lvl1"):
            n = len(sub)
            n_c = sub["cid"].nunique()
            m = float(sub["val"].mean())
            w_class = AA_CHEM_CLASS.get(g.split("->")[0], 'unk')
            m_class = AA_CHEM_CLASS.get(g.split("->")[1], 'unk')
            parent = l2_stats.get(f"{w_class}->{m_class}", {}).get("shrunk", self.global_mean)
            lam = n / (n + self.tau)
            shrunk = lam * m + (1.0 - lam) * parent
            l1_stats[g] = {"shrunk": shrunk, "n": n, "n_c": n_c}

        self.priors = {
            "l1": l1_stats,
            "l2": l2_stats,
            "l3": l3_stats,
            "l4": l4_stats,
            "l5": l5_stats,
            "global": self.global_mean
        }
        return self

    def predict(self, wt_list: List[str], mut_list: List[str]) -> np.ndarray:
        preds = np.zeros(len(wt_list), dtype=np.float64)
        for i, (w, m) in enumerate(zip(wt_list, mut_list)):
            lvl1 = f"{w}->{m}"
            lvl2 = f"{AA_CHEM_CLASS.get(w, 'unk')}->{AA_CHEM_CLASS.get(m, 'unk')}"
            lvl3 = get_charge_dir(w, m)
            lvl4 = get_hydro_dir(w, m)
            lvl5 = AA_CHEM_CLASS.get(w, 'unk')

            p1 = self.priors["l1"].get(lvl1)
            if p1 and p1["n"] >= self.min_mutations and p1["n_c"] >= self.min_complexes:
                preds[i] = p1["shrunk"]
                continue

            p2 = self.priors["l2"].get(lvl2)
            if p2 and p2["n"] >= self.min_mutations and p2["n_c"] >= self.min_complexes:
                preds[i] = p2["shrunk"]
                continue

            p3 = self.priors["l3"].get(lvl3)
            if p3 and p3["n"] >= self.min_mutations:
                preds[i] = p3["shrunk"]
                continue

            p4 = self.priors["l4"].get(lvl4)
            if p4 and p4["n"] >= self.min_mutations:
                preds[i] = p4["shrunk"]
                continue

            p5 = self.priors["l5"].get(lvl5)
            if p5:
                preds[i] = p5["shrunk"]
                continue

            preds[i] = self.priors.get("global", 0.0)

        return preds


class CrossComplexAnalogueModel:
    """Computes nearest cross-complex neighbours in target-free feature space
    and calculates empirical success rates P(U(a) > 0 | neighbours)."""

    def __init__(self, k_neighbours: int = 15):
        self.k = k_neighbours
        self.X_train = None
        self.cids_train = None
        self.e_train = None

    def fit(self, X_train: np.ndarray, cids_train: np.ndarray, e_train: np.ndarray):
        self.X_train = np.asarray(X_train, dtype=np.float64)
        self.cids_train = np.asarray(cids_train)
        self.e_train = np.asarray(e_train, dtype=np.float64)
        return self

    def evaluate_analogue_success(self, X_query: np.ndarray, cids_query: np.ndarray,
                                  action: float) -> np.ndarray:
        """For a candidate action, computes the fraction of cross-complex nearest neighbours
        where U(a) = 2*a*e - a^2 > 0."""
        N_q = len(X_query)
        success_rates = np.zeros(N_q, dtype=np.float64)

        if action == 0.0:
            return np.full(N_q, 0.5)

        for i in range(N_q):
            # Strict cross-complex isolation: exclude same complex
            mask = (self.cids_train != cids_query[i])
            if not np.any(mask):
                success_rates[i] = 0.5
                continue

            cand_X = self.X_train[mask]
            cand_e = self.e_train[mask]

            dists = np.sum((cand_X - X_query[i]) ** 2, axis=1)
            k_eff = min(self.k, len(dists))
            nearest_idx = np.argpartition(dists, k_eff - 1)[:k_eff]

            # Counterfactual utility on nearest neighbours
            u_nn = 2.0 * action * cand_e[nearest_idx] - (action ** 2)
            success_rates[i] = float(np.mean(u_nn > 0))

        return success_rates


def evaluate_safe_policy(
    utility_preds: np.ndarray,        # (N, |A|)
    utility_uncertainty: np.ndarray,  # (N, |A|)
    action_grid: np.ndarray,          # (|A|,)
    kappa: float = 1.0,
    conformal_lcb: Optional[np.ndarray] = None,  # (N, |A|)
    prob_improvement: Optional[np.ndarray] = None, # (N, |A|)
    prob_threshold: float = 0.52,
    active_budget_fraction: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluates the Safe Decision Policy with Abstention.
    Returns:
      selected_actions: (N,) optimal action a*(x) in action_grid
      safe_utility: (N,) estimated safe utility U_safe(x, a*)
    """
    N = utility_preds.shape[0]
    n_actions = len(action_grid)

    # 1. Compute conservative utility: U_safe(x, a) = U_pred - kappa * sigma_U
    u_safe = utility_preds - kappa * utility_uncertainty
    # Zero action always has utility 0
    zero_idx = np.where(action_grid == 0.0)[0][0]
    u_safe[:, zero_idx] = 0.0

    # 2. Conformal LCB constraint (if supplied)
    if conformal_lcb is not None:
        lcb_mask = (conformal_lcb > 0)
        lcb_mask[:, zero_idx] = True
        u_safe = np.where(lcb_mask, u_safe, -1e6)

    # 3. Improvement probability threshold (if supplied)
    if prob_improvement is not None:
        prob_mask = (prob_improvement >= prob_threshold)
        prob_mask[:, zero_idx] = True
        u_safe = np.where(prob_mask, u_safe, -1e6)

    # 4. Greedy best action selection
    best_action_indices = np.argmax(u_safe, axis=1)
    best_actions = action_grid[best_action_indices]
    best_utilities = np.max(u_safe, axis=1)

    # 5. Abstention rule: if max utility <= 0, abstain (a* = 0)
    abstain_mask = (best_utilities <= 0.0) | (best_actions == 0.0)
    best_actions[abstain_mask] = 0.0
    best_utilities[abstain_mask] = 0.0

    # 6. Active-budget filtering: enforce maximum active fraction
    active_indices = np.where(best_actions != 0.0)[0]
    max_active = int(np.floor(N * active_budget_fraction))

    if len(active_indices) > max_active:
        # Rank active candidates by estimated safe utility
        active_utils = best_utilities[active_indices]
        cutoff_rank = np.argsort(-active_utils)
        keep_active = active_indices[cutoff_rank[:max_active]]
        prune_active = active_indices[cutoff_rank[max_active:]]
        best_actions[prune_active] = 0.0
        best_utilities[prune_active] = 0.0

    return best_actions, best_utilities
