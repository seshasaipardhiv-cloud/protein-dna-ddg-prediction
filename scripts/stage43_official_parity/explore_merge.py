import pandas as pd, numpy as np

df_audit = pd.read_csv('results/stage42/PDA_MUTPRED_DATASET_AUDIT.csv')
df_iface = pd.read_csv('data/stage2_features/interface_physics_train.csv')
df_expanded = pd.read_csv('data/expanded/expanded_train_pool.csv')

# Build canon_key from audit (same format as expanded_train and interface_physics)
df_audit['canon_key'] = (
    df_audit['pdb_id'].str.upper() + '_' +
    df_audit['chain'].astype(str) + '_' +
    df_audit['position'].astype(str) + '_' +
    df_audit['wt_aa'] + '_' +
    df_audit['mut_aa']
)

iface_keys = set(df_iface['canon_key'])
df_audit['has_physics'] = df_audit['canon_key'].isin(iface_keys)
total_match = df_audit['has_physics'].sum()
print(f'Audit total rows: {len(df_audit)}')
print(f'Audit -> iface match: {total_match}/{len(df_audit)} ({100*total_match/len(df_audit):.1f}%)')

ds = df_audit[df_audit['dna_strand'] == 'Double']
ds_match = ds['has_physics'].sum()
print(f'DS rows: {len(ds)}')
print(f'DS audit -> iface match: {ds_match}/{len(ds)} ({100*ds_match/len(ds):.1f}%)')

ds_filt = ds[ds['ddg'].abs() <= 7]
ds_filt_match = ds_filt['has_physics'].sum()
print(f'DS |ddg|<=7: {len(ds_filt)}, physics match: {ds_filt_match} ({100*ds_filt_match/len(ds_filt):.1f}%)')
print()

# Stage42 feature file has 1169 rows, same as audit — they are row-aligned
df42 = pd.read_parquet('results/stage42/pda_features_paper_replica.parquet')
print(f'Stage42 pda rows: {len(df42)}, audit rows: {len(df_audit)}, same={len(df42)==len(df_audit)}')

df_merged = pd.concat([df_audit.reset_index(drop=True), df42.reset_index(drop=True)], axis=1)
print('Merged shape:', df_merged.shape)

ds_merged = df_merged[df_merged['dna_strand'] == 'Double']
ds_clean = ds_merged[ds_merged['ddg'].abs() <= 7]
print(f'DS rows after ddg filter: {len(ds_clean)}')
print()

contact_cols = ['total_contacts', 'contacts_CN', 'contacts_OO', 'contacts_NP', 'contacts_NO',
                'hb_sidechain_wt', 'sc_donors_wt', 'sc_donors_mut', 'delta_donors',
                'delta_hydropathy', 'wt_hydropathy', 'mut_hydropathy', 'delta_cf_helix']
print('Feature correlations with ddg (DS, |ddg|<=7):')
for c in contact_cols:
    if c in ds_clean.columns:
        r = ds_clean[c].corr(ds_clean['ddg'])
        print(f'  {c}: r={r:.4f}')
    else:
        print(f'  {c}: NOT FOUND')

# Save merged DS dataset
ds_clean.to_csv('data/stage43_official/features/ds_merged_features.csv', index=False)
print()
print('Saved DS merged features to data/stage43_official/features/ds_merged_features.csv')
