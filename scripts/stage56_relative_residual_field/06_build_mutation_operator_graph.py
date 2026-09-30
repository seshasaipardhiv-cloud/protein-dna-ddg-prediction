"""
Stage 56 — Step 06: Build mutation operator graph.
Nodes = mutation operators (e.g. R→A, K→A, F→Y)
Edges = transformation similarity.
Hierarchical shrinkage with ≥10 mutations / ≥5 independent complexes.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import median_abs_deviation

OUT = Path("results/stage56")

decomp  = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
oof_r   = pd.read_csv("results/stage55/stage55_oof_residuals.csv")

# Merge mutation_operator if not in decomp
if "mutation_operator" not in decomp.columns:
    decomp = decomp.merge(
        oof_r[["mutation_id","mutation_operator","wild_type","mutant"]].drop_duplicates(),
        on="mutation_id", how="left"
    )
else:
    if "wild_type" not in decomp.columns:
        decomp = decomp.merge(
            oof_r[["mutation_id","wild_type","mutant"]].drop_duplicates(),
            on="mutation_id", how="left"
        )

# Build operator string if missing
if "mutation_operator" not in decomp.columns or decomp["mutation_operator"].isna().all():
    decomp["mutation_operator"] = decomp["wild_type"].fillna("X") + "→" + decomp["mutant"].fillna("X")

# ── Per-operator statistics ────────────────────────────────────────────────────
op_records = []
for op, grp in decomp.groupby("mutation_operator"):
    n_mut  = len(grp)
    n_cids = grp["complex_id"].nunique()
    vals   = grp["z_centered"].dropna().values
    e_vals = grp["e_55"].dropna().values

    wt  = op.split("→")[0] if "→" in op else op[0]
    mut = op.split("→")[1] if "→" in op else op[-1]

    op_records.append({
        "operator":    op,
        "wt":          wt,
        "mut":         mut,
        "n_mutations": n_mut,
        "n_complexes": n_cids,
        "trusted":     (n_mut >= 10) and (n_cids >= 5),
        # Centered residual tendency
        "mu_delta":    float(np.median(vals)) if len(vals) >= 1 else np.nan,
        "mad_delta":   float(median_abs_deviation(vals, scale="normal")) if len(vals) >= 2 else np.nan,
        "mean_delta":  float(vals.mean()) if len(vals) >= 1 else np.nan,
        # Raw residual tendency
        "mu_raw":      float(np.median(e_vals)) if len(e_vals) >= 1 else np.nan,
        "mad_raw":     float(median_abs_deviation(e_vals, scale="normal")) if len(e_vals) >= 2 else np.nan,
    })

op_df = pd.DataFrame(op_records)

# ── Hierarchical shrinkage ────────────────────────────────────────────────────
# Parent grouping: by WT amino acid
parent_stats = {}
for wt, grp in op_df.groupby("wt"):
    vals = op_df.loc[op_df["wt"]==wt, "mu_delta"].dropna()
    parent_stats[wt] = float(vals.mean()) if len(vals) >= 1 else 0.0

# Global mean
global_mu = float(op_df["mu_delta"].dropna().mean())

def shrink(row):
    """Apply hierarchical shrinkage: operator → WT-parent → global."""
    n   = row["n_mutations"]
    mu  = row["mu_delta"]
    mad = row["mad_delta"] if not np.isnan(row["mad_delta"]) else 1.0
    parent_mu = parent_stats.get(row["wt"], global_mu)

    if np.isnan(mu):
        return global_mu

    # Reliability weight: more mutations, more trust
    # λ_g = n / (n + c), where c controls shrinkage strength
    c    = 10.0
    lam  = n / (n + c)
    mu_shrunk = lam * mu + (1 - lam) * parent_mu
    return float(mu_shrunk)

op_df["mu_delta_shrunk"] = op_df.apply(shrink, axis=1)

# ── Operator similarity graph ─────────────────────────────────────────────────
AA_PROPS = {
    'A':{'charge':0,'hydro':1.8,'vol':67},
    'R':{'charge':1,'hydro':-4.5,'vol':148},
    'N':{'charge':0,'hydro':-3.5,'vol':96},
    'D':{'charge':-1,'hydro':-3.5,'vol':91},
    'C':{'charge':0,'hydro':2.5,'vol':86},
    'E':{'charge':-1,'hydro':-3.5,'vol':109},
    'Q':{'charge':0,'hydro':-3.5,'vol':114},
    'G':{'charge':0,'hydro':-0.4,'vol':48},
    'H':{'charge':0,'hydro':-3.2,'vol':118},
    'I':{'charge':0,'hydro':4.5,'vol':124},
    'L':{'charge':0,'hydro':3.8,'vol':124},
    'K':{'charge':1,'hydro':-3.9,'vol':135},
    'M':{'charge':0,'hydro':1.9,'vol':124},
    'F':{'charge':0,'hydro':2.8,'vol':135},
    'P':{'charge':0,'hydro':-1.6,'vol':90},
    'S':{'charge':0,'hydro':-0.8,'vol':73},
    'T':{'charge':0,'hydro':-0.7,'vol':93},
    'W':{'charge':0,'hydro':-0.9,'vol':163},
    'Y':{'charge':0,'hydro':-1.3,'vol':141},
    'V':{'charge':0,'hydro':4.2,'vol':105},
    'X':{'charge':0,'hydro':0,'vol':0},
}

def op_vec(wt, mut):
    w = AA_PROPS.get(wt, AA_PROPS['X'])
    m = AA_PROPS.get(mut, AA_PROPS['X'])
    return np.array([
        m['charge']-w['charge'],
        m['hydro']  -w['hydro'],
        (m['vol']   -w['vol'])/100.0,
    ])

op_df["wt"]  = op_df["operator"].apply(lambda x: x.split("→")[0] if "→" in x else "X")
op_df["mut"] = op_df["operator"].apply(lambda x: x.split("→")[1] if "→" in x else "X")
op_df["op_vec"] = op_df.apply(lambda r: op_vec(r["wt"], r["mut"]), axis=1)

# Edge similarity (cosine) — stored for querying
edge_records = []
ops = op_df["operator"].tolist()
vecs = np.array(op_df["op_vec"].tolist())
norms = np.linalg.norm(vecs, axis=1, keepdims=True)
norms[norms == 0] = 1.0
vecs_n = vecs / norms

for i in range(len(ops)):
    sims = vecs_n @ vecs_n[i]
    top5 = np.argsort(-sims)[1:6]
    for j in top5:
        edge_records.append({
            "op_from": ops[i],
            "op_to":   ops[j],
            "cosine_sim": float(sims[j]),
        })

edge_df = pd.DataFrame(edge_records)

print("=" * 60)
print("STAGE 56 — MUTATION OPERATOR GRAPH")
print("=" * 60)
print(f"N operators: {len(op_df)}")
print(f"Trusted ops (≥10 mut, ≥5 cid): {op_df['trusted'].sum()}")
print(f"\nTop trusted operators by |mu_delta_shrunk|:")
top = op_df[op_df["trusted"]].sort_values("mu_delta_shrunk", key=abs, ascending=False).head(10)
print(top[["operator","n_mutations","n_complexes","mu_delta","mu_delta_shrunk","mad_delta"]].to_string(index=False))

op_df.drop(columns=["op_vec"], inplace=True)
op_df.to_csv(OUT / "stage56_operator_graph.csv", index=False)
edge_df.to_csv(OUT / "stage56_operator_edges.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_operator_graph.csv'}")
print(f"Written → {OUT / 'stage56_operator_edges.csv'}")
