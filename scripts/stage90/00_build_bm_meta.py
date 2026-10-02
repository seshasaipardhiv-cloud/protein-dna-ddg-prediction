"""Build benchmark metadata lookup: PDB, chain_id, residue position for each benchmark mutation."""
import pandas as pd, numpy as np, re
import pyarrow.parquet as pq

bm = pq.read_table('data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet').to_pandas()

def parse_bm_mutid(mid):
    m = re.match(r'BENCH_([A-Z0-9]+)_([A-Z]+)_([A-Z])(\d+)([A-Z])', str(mid))
    if m:
        return m.group(1), m.group(2), m.group(3), int(m.group(4)), m.group(5)
    return None, None, None, None, None

parsed = [parse_bm_mutid(mid) for mid in bm['mutation_id']]
bm['b_pdb']   = [p[0] for p in parsed]
bm['b_chain'] = [p[1] for p in parsed]
bm['b_wt']    = [p[2] for p in parsed]
bm['b_pos']   = [p[3] for p in parsed]
bm['b_mut']   = [p[4] for p in parsed]

print(f"Parsed: {bm['b_pos'].notna().mean():.2%}")
print(bm[['b_pdb','b_chain','b_wt','b_pos','b_mut','mutation_id']].head(10).to_string())

s76 = pd.read_csv('results/stage76/STAGE76_PREDICTIONS.csv')
print(f"\ns76 len: {len(s76)}, bm len: {len(bm)}")
for i in range(10):
    s_row = s76.iloc[i]
    b_row = bm.iloc[i]
    print(f"i={i}: s76=({s_row.complex_id},{s_row.wild_type},{s_row.mutant}) "
          f"bm=({b_row.b_pdb},{b_row.b_chain},{b_row.b_wt},{b_row.b_pos},{b_row.b_mut})")

# Save the metadata for use in SCEK
meta = bm[['b_pdb','b_chain','b_wt','b_pos','b_mut','mutation_id']].copy()
meta.index = range(len(meta))
meta.to_csv('results/stage90/STAGE90_BENCHMARK_MUTATION_META.csv', index=True, index_label='row_idx')
print("\nSaved: results/stage90/STAGE90_BENCHMARK_MUTATION_META.csv")
