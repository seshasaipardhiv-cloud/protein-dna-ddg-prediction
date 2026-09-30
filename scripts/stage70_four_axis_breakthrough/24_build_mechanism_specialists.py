"""
Stage 70 - Script 24: Mechanism Specialist Partitioning
Identifies dominant physical mechanism per mutation based purely on structural features:
  1. Electrostatic-dominant
  2. H-bond-dominant
  3. Packing-dominant
  4. Solvation-dominant
  5. DNA-stacking-dominant
  6. Shape / Network propagation
  7. Cross-partner coupling
Outputs:
  results/stage70/stage70_mechanism_partitions.npz
"""
import numpy as np

def main():
    print("=== Stage 70 - Step 24: Mechanism Specialist Partitioning ===")
    
    mv = np.load("results/stage69/stage69_multiview_representations.npz")
    V_dev = mv['V_dev']
    V_bm  = mv['V_bm']
    
    # 7 primary physical mechanism groups mapped from multi-view channels
    # 0: Electrostatic, 1: H-bond, 2: Packing, 3: Solvation, 4: DNA Stacking, 5: Shape/Network, 6: Cross-partner
    m_dev = np.argmax(np.abs(V_dev[:, :7]), axis=1)
    m_bm  = np.argmax(np.abs(V_bm[:, :7]), axis=1)
    
    out_file = "results/stage70/stage70_mechanism_partitions.npz"
    np.savez_compressed(
        out_file,
        m_dev=m_dev.astype(np.int32),
        m_bm=m_bm.astype(np.int32),
        n_mechanisms=7
    )
    print(f"  Partitioned development mutations across 7 physical mechanisms: {np.bincount(m_dev)}")
    print(f"  Partitioned benchmark mutations across 7 physical mechanisms: {np.bincount(m_bm)}")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
