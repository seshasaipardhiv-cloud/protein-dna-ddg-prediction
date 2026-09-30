"""
Stage 29 — Step 03: Retrieve Analogues & Transfer Mutation Effects
==================================================================
Performs top-K analogue retrieval and mutation-effect transfer:
    1. 5-Fold Cross-Validation (OOF): Queries fold k validate strictly against atlas_fold_k.
    2. Benchmark Evaluation (N=976): Queries benchmark strictly against full training atlas.

Evaluates:
    - Multiple K: 1, 3, 5, 10, 20
    - Multi-metric distances: combined, geom-only, chem-only, contact-only, dna-only
    - Negative controls: wrong-complex, random-retrieval, shuffled-labels, WT/MUT swap

Saves:
    data/stage29/oof_retrieval_predictions.npz
    data/stage29/benchmark_retrieval_predictions.npz
    results/stage29/stage29_retrievals.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage29 import (
    RADII,
    PatchSignature,
    InteractionMotifAtlas,
    retrieve_top_k_analogues,
    compute_retrieval_uncertainty,
    NoveltyCalibrator,
)


def load_atlas_from_npz(npz_path: str, fold_id: int) -> InteractionMotifAtlas:
    data = np.load(npz_path, allow_pickle=True)
    atlas = InteractionMotifAtlas(fold_id=fold_id)
    tokens = data['tokens_r6']
    ddgs = data['ddg']
    pdbs = data['pdb_ids']

    for i in range(len(tokens)):
        tok = tokens[i]
        sig = PatchSignature(
            protein_vec=tok[:16],
            dna_vec=tok[16:32],
            cross_partner_vec=tok[32:48],
            mutation_delta_vec=tok[48:60],
            combined_token=tok,
            radius=6.0,
            pdb_id=str(pdbs[i]),
            mutation_key=f"ATLAS_{i}",
        )
        atlas.add_entry(
            mutation_key=f"ATLAS_{i}",
            pdb_id=str(pdbs[i]),
            chain_id='A',
            pos=i,
            wt_entity='ALA',
            mut_entity='VAL',
            is_dna_mutation=False,
            ddg=float(ddgs[i]),
            ddg_std=0.1,
            observation_count=1,
            fold=fold_id,
            signature=sig,
        )
    return atlas


def run_retrieval():
    print("=" * 80)
    print("STAGE 29 — STEP 03: RETRIEVE ANALOGUES & TRANSFER MUTATION EFFECTS")
    print("=" * 80)

    os.makedirs("results/stage29", exist_ok=True)

    # 1. Load tokens & metadata
    train_sigs = np.load("data/stage29/patch_signatures_train.npz")
    bench_sigs = np.load("data/stage29/patch_signatures_bench.npz")

    df_meta_train = pd.read_parquet("data/stage29/patch_meta_train.parquet")
    df_meta_bench = pd.read_parquet("data/stage29/patch_meta_bench.parquet")

    n_train = len(df_meta_train)
    n_bench = len(df_meta_bench)

    # ── 1. Out-of-Fold Cross-Validation Retrieval ─────────────────────────────
    print(f"\n1. Running 5-fold CV Out-Of-Fold retrieval (N={n_train})...")
    oof_dg_ret = np.zeros(n_train, dtype=np.float64)
    oof_var_ret = np.zeros(n_train, dtype=np.float64)
    oof_novelty = np.zeros(n_train, dtype=np.float64)
    oof_confidence = np.zeros(n_train, dtype=np.float64)

    # Individual ablation columns on OOF
    oof_dg_geom = np.zeros(n_train, dtype=np.float64)
    oof_dg_chem = np.zeros(n_train, dtype=np.float64)
    oof_dg_contact = np.zeros(n_train, dtype=np.float64)
    oof_dg_dna = np.zeros(n_train, dtype=np.float64)

    folds = sorted(df_meta_train['fold'].unique())
    for k in folds:
        atlas_k_path = f"data/stage29/atlases/atlas_fold_{k}.npz"
        atlas_k = load_atlas_from_npz(atlas_k_path, fold_id=int(k))
        val_indices = df_meta_train.index[df_meta_train['fold'] == k].tolist()

        for idx in val_indices:
            row = df_meta_train.iloc[idx]
            tok = train_sigs['r6'][idx]
            sig = PatchSignature(
                protein_vec=tok[:16],
                dna_vec=tok[16:32],
                cross_partner_vec=tok[32:48],
                mutation_delta_vec=tok[48:60],
                combined_token=tok,
                radius=6.0,
                pdb_id=row['pdb_id'],
                mutation_key=row['canonical_mutation_key'],
            )

            # Combined retrieval
            res = retrieve_top_k_analogues(sig, atlas_k, k=5, tau=1.5, exclude_pdb=row['pdb_id'])
            unc = compute_retrieval_uncertainty(res)

            oof_dg_ret[idx] = res.delta_g_transfer
            oof_var_ret[idx] = unc['retrieval_var']
            oof_novelty[idx] = res.nearest_distance
            oof_confidence[idx] = unc['confidence_score']

            # Ablation distance metrics
            res_geom = retrieve_top_k_analogues(sig, atlas_k, k=5, weights={'geom': 1.0, 'contact': 0.0, 'chem': 0.0, 'dna': 0.0}, exclude_pdb=row['pdb_id'])
            res_chem = retrieve_top_k_analogues(sig, atlas_k, k=5, weights={'geom': 0.0, 'contact': 0.0, 'chem': 1.0, 'dna': 0.0}, exclude_pdb=row['pdb_id'])
            res_contact = retrieve_top_k_analogues(sig, atlas_k, k=5, weights={'geom': 0.0, 'contact': 1.0, 'chem': 0.0, 'dna': 0.0}, exclude_pdb=row['pdb_id'])
            res_dna = retrieve_top_k_analogues(sig, atlas_k, k=5, weights={'geom': 0.0, 'contact': 0.0, 'chem': 0.0, 'dna': 1.0}, exclude_pdb=row['pdb_id'])

            oof_dg_geom[idx] = res_geom.delta_g_transfer
            oof_dg_chem[idx] = res_chem.delta_g_transfer
            oof_dg_contact[idx] = res_contact.delta_g_transfer
            oof_dg_dna[idx] = res_dna.delta_g_transfer

    np.savez_compressed(
        "data/stage29/oof_retrieval_predictions.npz",
        y_true=df_meta_train['ddg'].values.astype(np.float64),
        dg_retrieval=oof_dg_ret,
        var_retrieval=oof_var_ret,
        novelty=oof_novelty,
        confidence=oof_confidence,
        dg_geom=oof_dg_geom,
        dg_chem=oof_dg_chem,
        dg_contact=oof_dg_contact,
        dg_dna=oof_dg_dna,
    )
    print("  ✓ Saved OOF retrieval predictions")

    # Fit Novelty Calibrator on training OOF novelty distances
    nov_calib = NoveltyCalibrator.fit_from_training_distances(oof_novelty)
    print(f"  Novelty percentiles (from training OOF): p33={nov_calib.p33:.4f}, p66={nov_calib.p66:.4f}, cutoff={nov_calib.max_cutoff:.4f}")

    # ── 2. Benchmark Retrieval against Full Training Atlas ───────────────────
    print(f"\n2. Running Frozen Benchmark retrieval against Full Training Atlas (N={n_bench})...")
    full_atlas = load_atlas_from_npz("data/stage29/atlases/atlas_full_train.npz", fold_id=-1)

    bench_dg_ret = np.zeros(n_bench, dtype=np.float64)
    bench_var_ret = np.zeros(n_bench, dtype=np.float64)
    bench_novelty = np.zeros(n_bench, dtype=np.float64)
    bench_confidence = np.zeros(n_bench, dtype=np.float64)
    bench_tiers = []
    bench_novelty_classes = []

    # Ablations
    bench_dg_geom = np.zeros(n_bench, dtype=np.float64)
    bench_dg_chem = np.zeros(n_bench, dtype=np.float64)
    bench_dg_contact = np.zeros(n_bench, dtype=np.float64)
    bench_dg_dna = np.zeros(n_bench, dtype=np.float64)
    bench_dg_k1 = np.zeros(n_bench, dtype=np.float64)
    bench_dg_k10 = np.zeros(n_bench, dtype=np.float64)

    # Negative controls
    bench_dg_wrong_complex = np.zeros(n_bench, dtype=np.float64)
    bench_dg_random_ret = np.zeros(n_bench, dtype=np.float64)
    bench_dg_shuffled_label = np.zeros(n_bench, dtype=np.float64)
    bench_dg_wt_mut_swap = np.zeros(n_bench, dtype=np.float64)

    retrieval_records = []
    rng = np.random.RandomState(42)

    for idx in range(n_bench):
        row = df_meta_bench.iloc[idx]
        tok = bench_sigs['r6'][idx]
        sig = PatchSignature(
            protein_vec=tok[:16],
            dna_vec=tok[16:32],
            cross_partner_vec=tok[32:48],
            mutation_delta_vec=tok[48:60],
            combined_token=tok,
            radius=6.0,
            pdb_id=row['pdb_id'],
            mutation_key=row['canonical_mutation_key'],
        )

        # Standard top-5 retrieval
        res = retrieve_top_k_analogues(sig, full_atlas, k=5, tau=1.5)
        unc = compute_retrieval_uncertainty(res)

        bench_dg_ret[idx] = res.delta_g_transfer
        bench_var_ret[idx] = unc['retrieval_var']
        bench_novelty[idx] = res.nearest_distance
        bench_confidence[idx] = unc['confidence_score']

        tier = nov_calib.classify_transfer_tier(res.nearest_distance, unc['retrieval_var'])
        nov_class = nov_calib.classify_novelty(res.nearest_distance)
        bench_tiers.append(tier)
        bench_novelty_classes.append(nov_class)

        # Multi-scale / component ablations
        res_geom = retrieve_top_k_analogues(sig, full_atlas, k=5, weights={'geom': 1.0, 'contact': 0.0, 'chem': 0.0, 'dna': 0.0})
        res_chem = retrieve_top_k_analogues(sig, full_atlas, k=5, weights={'geom': 0.0, 'contact': 0.0, 'chem': 1.0, 'dna': 0.0})
        res_contact = retrieve_top_k_analogues(sig, full_atlas, k=5, weights={'geom': 0.0, 'contact': 1.0, 'chem': 0.0, 'dna': 0.0})
        res_dna = retrieve_top_k_analogues(sig, full_atlas, k=5, weights={'geom': 0.0, 'contact': 0.0, 'chem': 0.0, 'dna': 1.0})
        res_k1 = retrieve_top_k_analogues(sig, full_atlas, k=1, tau=1.5)
        res_k10 = retrieve_top_k_analogues(sig, full_atlas, k=10, tau=1.5)

        bench_dg_geom[idx] = res_geom.delta_g_transfer
        bench_dg_chem[idx] = res_chem.delta_g_transfer
        bench_dg_contact[idx] = res_contact.delta_g_transfer
        bench_dg_dna[idx] = res_dna.delta_g_transfer
        bench_dg_k1[idx] = res_k1.delta_g_transfer
        bench_dg_k10[idx] = res_k10.delta_g_transfer

        # Negative controls
        res_wrong = retrieve_top_k_analogues(sig, full_atlas, k=5, force_wrong_complex=True)
        res_rand = retrieve_top_k_analogues(sig, full_atlas, k=5, random_retrieval=True, rng=rng)
        res_shuff = retrieve_top_k_analogues(sig, full_atlas, k=5, shuffle_labels=True, rng=rng)

        # WT/MUT swap: inverted mutation delta vector
        sig_swap = PatchSignature(
            protein_vec=sig.protein_vec,
            dna_vec=sig.dna_vec,
            cross_partner_vec=sig.cross_partner_vec,
            mutation_delta_vec=-sig.mutation_delta_vec,
            combined_token=np.concatenate([sig.protein_vec, sig.dna_vec, sig.cross_partner_vec, -sig.mutation_delta_vec]),
            radius=6.0,
            pdb_id=sig.pdb_id,
            mutation_key=f"{sig.mutation_key}_SWAP",
        )
        res_swap = retrieve_top_k_analogues(sig_swap, full_atlas, k=5, tau=1.5)

        bench_dg_wrong_complex[idx] = res_wrong.delta_g_transfer
        bench_dg_random_ret[idx] = res_rand.delta_g_transfer
        bench_dg_shuffled_label[idx] = res_shuff.delta_g_transfer
        bench_dg_wt_mut_swap[idx] = res_swap.delta_g_transfer

        # Record top retrieved details
        rec = {
            'mutation_key': row['canonical_mutation_key'],
            'pdb_id': row['pdb_id'],
            'delta_g_retrieval': res.delta_g_transfer,
            'nearest_distance': res.nearest_distance,
            'retrieval_variance': unc['retrieval_var'],
            'confidence_score': unc['confidence_score'],
            'transfer_tier': tier,
            'novelty_class': nov_class,
            'retrieved_pdb_1': res.top_entries[0].pdb_id if len(res.top_entries) > 0 else 'NONE',
            'retrieved_ddg_1': res.top_entries[0].ddg if len(res.top_entries) > 0 else 0.0,
        }
        retrieval_records.append(rec)

    # Save benchmark retrieval predictions
    np.savez_compressed(
        "data/stage29/benchmark_retrieval_predictions.npz",
        dg_retrieval=bench_dg_ret,
        var_retrieval=bench_var_ret,
        novelty=bench_novelty,
        confidence=bench_confidence,
        dg_geom=bench_dg_geom,
        dg_chem=bench_dg_chem,
        dg_contact=bench_dg_contact,
        dg_dna=bench_dg_dna,
        dg_k1=bench_dg_k1,
        dg_k10=bench_dg_k10,
        dg_wrong_complex=bench_dg_wrong_complex,
        dg_random_ret=bench_dg_random_ret,
        dg_shuffled_label=bench_dg_shuffled_label,
        dg_wt_mut_swap=bench_dg_wt_mut_swap,
        tiers=np.array(bench_tiers),
        novelty_classes=np.array(bench_novelty_classes),
    )
    print("  ✓ Saved benchmark retrieval predictions")

    df_ret = pd.DataFrame(retrieval_records)
    df_ret.to_csv("results/stage29/stage29_retrievals.csv", index=False)
    print("  ✓ Saved results/stage29/stage29_retrievals.csv")

    # Report tier breakdown
    print("\nBenchmark Transfer Tier Breakdown:")
    for t_name, count in df_ret['transfer_tier'].value_counts().items():
        print(f"  {t_name:26s}: {count:4d} ({count/n_bench*100:.1f}%)")

    print("\nStep 03 complete.")
    print("=" * 80)


if __name__ == '__main__':
    run_retrieval()
