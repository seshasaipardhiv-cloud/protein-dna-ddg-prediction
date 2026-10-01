"""
Stage 79 - Script 02: Canonicalize Mutations and Document Key Formats
Demonstrates normalization rules on standard test mutations, DNA mutations,
and complex identifiers, verifying that distinct mutations are not collapsed.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.stage79_full_pool.canonical_utils import build_canonical_keys, clean_position, clean_entity, is_dna_mutation

def main():
    print("=== Stage 79 - Step 02: Canonicalize Mutation Keys ===")
    
    test_cases = [
        # (pdb, chain, wt, pos, mut, complex_id, source)
        ("1a02", "f", "lys", 148, "ala", "COMPLEX_1A02_F", "SAMPDI"),
        ("1A02", "F", "K", "148.0", "A", "", "PROT"),
        ("1ecr", "b", "at", "312", "cg", "COMPLEX_1ECR_B", "NABE_DNA"),
        ("6mht", "a", "q", 301, "a", "", "NABE"),
        ("2ld5", "a", "arg", "52A", "leu", "", "PDB_INSERTION"),
        ("5gkf", "c", "TT", "8", "GG", "", "SILVER_DNA")
    ]
    
    print("\n  Normalization Verification:")
    for tc in test_cases:
        res = build_canonical_keys(tc[0], tc[1], tc[2], tc[3], tc[4], tc[5], tc[6])
        dna_flag = is_dna_mutation(res['wt_key'], res['mut_key'])
        print(f"    Raw: {tc} -> Key: {res['mutation_key']}, Complex: {res['complex_key']}, DNA: {dna_flag}")
        
    # Verify invariants:
    # 1. 1a02_f_lys_148_ala must match 1A02_F_K_148.0_A
    k1 = build_canonical_keys("1a02", "f", "lys", 148, "ala")['mutation_key']
    k2 = build_canonical_keys("1A02", "F", "K", "148.0", "A")['mutation_key']
    assert k1 == k2 == "1A02_F_K_148_A", f"Canonical key mismatch: {k1} != {k2}"
    print(f"\n  Invariant 1 PASSED: 3-letter code vs 1-letter code canonicalized to {k1}")
    
    # 2. Distinct positions or mutations must not merge
    k3 = build_canonical_keys("1A02", "F", "K", 149, "A")['mutation_key']
    assert k1 != k3, "Distinct mutations merged!"
    print(f"  Invariant 2 PASSED: K148A != K149A ({k1} != {k3})")
    
    print("  Canonical key library verified successfully.")

if __name__ == "__main__":
    main()
