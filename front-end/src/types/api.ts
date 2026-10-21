export interface ChainResidue {
  resname: string;
  resseq: number;
  icode: string;
  one_letter: string;
  n_atoms: number;
}

export interface ChainInfo {
  chain_id: string;
  chain_type: 'protein' | 'dna' | 'rna' | 'hetero' | 'unknown';
  n_residues: number;
  residues: ChainResidue[];
}

export interface StructureSummary {
  chains: ChainInfo[];
  total_atoms: number;
  n_models: number;
}

export interface StructureLoadResult {
  pdb_id?: string;
  filename?: string;
  pdb_text: string;
  summary: StructureSummary;
}

export interface MutationRequestPayload {
  mutation_type: 'protein' | 'dna';
  chain: string;
  residue_number: number;
  original_code: string;
  new_code: string;
  insertion_code?: string;
}

export interface MutationChemistry {
  delta_mw: number;
  delta_vol: number;
  delta_charge: number;
  delta_hydro: number;
  delta_polarity: number;
  delta_aromatic: number;
  delta_h_donors: number;
  delta_h_accept: number;
  delta_flex: number;
}

export interface DnaProperties {
  wt_base: { type: string; mw: number; h_donors: number; h_acceptors: number; base_pair: string };
  mut_base: { type: string; mw: number; h_donors: number; h_acceptors: number; base_pair: string };
  note: string;
}

export interface EmpiricalTargets {
  delta_contacts?: number | null;
  contacts_lost?: number | null;
  contacts_gained?: number | null;
  delta_hbonds?: number | null;
  hbonds_lost?: number | null;
  hbonds_gained?: number | null;
  delta_bsa?: number | null;
  delta_sasa_complex?: number | null;
  internal_deformation_8A?: number | null;
  ca_displacement?: number | null;
  local_rmsd?: number | null;
  interface_rmsd?: number | null;
  global_bb_rmsd?: number | null;
  delta_min_dna_dist?: number | null;
  delta_ca_phosphate_dist?: number | null;
  delta_major_groove_width?: number | null;
  delta_minor_groove_width?: number | null;
}

export interface TargetPrediction {
  value: number | null;
  uncertainty?: number | null;
  model: string;
  unit: string;
}

export interface Phase3Predictions {
  delta_contacts?: TargetPrediction;
  contacts_lost?: TargetPrediction;
  contacts_gained?: TargetPrediction;
  delta_hbonds?: TargetPrediction;
  hbonds_lost?: TargetPrediction;
  hbonds_gained?: TargetPrediction;
  delta_bsa?: TargetPrediction;
  delta_mut_res_sasa?: TargetPrediction;
  interface_rmsd?: TargetPrediction;
  global_bb_rmsd?: TargetPrediction;
  ca_displacement?: TargetPrediction;
  internal_deformation_8A?: TargetPrediction;
  delta_ca_phosphate_dist?: TargetPrediction;
  delta_major_groove_width?: TargetPrediction;
  delta_minor_groove_width?: TargetPrediction;
  prob_contact_loss?: TargetPrediction;
  prob_contact_gain?: TargetPrediction;
}

export interface SpecialistPrediction {
  pred_internal_deform: number | null;
  sigma_calibrated: number | null;
  architecture: string;
}

export interface EmpiricalData {
  pair_id: string;
  quality_tier: string;
  protein_family: string;
  targets: EmpiricalTargets;
  phase3_predictions?: Phase3Predictions;
  specialist_predictions: Record<string, SpecialistPrediction>;
}

export interface H5LivePrediction {
  model: string;
  internal_deformation_8A: number;
  sigma_calibrated: number;
  has_remodeling_prob: number | null;
  delta_contacts: number | null;
}

export interface InterfaceContext {
  n_nearby_atoms: number;
  n_protein_atoms: number;
  n_dna_atoms: number;
  min_dna_dist: number;
  packing_density_8A: number;
  at_interface: boolean;
}

export interface PredictionResult {
  pdb_id: string;
  mutation: {
    mutation_type: 'protein' | 'dna';
    chain: string;
    residue_number: number;
    original_code: string;
    new_code: string;
    mutation_string: string;
  };
  interface_context: InterfaceContext;
  empirical_data: EmpiricalData | null;
  phase3_predictions?: Phase3Predictions | null;
  model_predictions: {
    H5_tabular?: H5LivePrediction;
  };
  specialist_predictions?: Record<string, SpecialistPrediction>;
  mutation_chemistry: MutationChemistry | null;
  dna_properties: DnaProperties | null;
  center_position: [number, number, number] | null;
  warnings: string[];
}

export interface ValidationResult {
  valid: boolean;
  error?: string;
  mutation_type?: 'protein' | 'dna';
  residue?: { resname: string; resseq: number; chain: string; one_letter: string };
  nucleotide?: { resname: string; resseq: number; chain: string; one_letter: string };
  center_position?: [number, number, number] | null;
}

export interface InteractionItem {
  prot_chain: string;
  prot_res: number;
  prot_resname: string;
  prot_atom: string;
  prot_coord: [number, number, number];
  dna_chain: string;
  dna_res: number;
  dna_resname: string;
  dna_atom: string;
  dna_coord: [number, number, number];
  dist: number;
}

export interface InteractionsResult {
  contacts: InteractionItem[];
  hbonds: InteractionItem[];
  n_contacts: number;
  n_hbonds: number;
}

export interface ExamplePair {
  pair_id: string;
  WT_PDB: string;
  MUT_PDB: string;
  mutation_string: string;
  protein_family: string;
  chain: string;
  resseq: number;
  orig: string;
  mut: string;
  quality_tier: string;
  description: string;
}

export interface ArtifactStatus {
  available: boolean;
  path: string;
  description?: string;
  n_pairs?: number;
}

export interface ModelStatusResult {
  artifacts: Record<string, ArtifactStatus>;
}

export type RepresentationType = 'cartoon' | 'ball-and-stick' | 'stick' | 'line' | 'surface' | 'spacefill';
export type ColorMode = 'chain' | 'element' | 'residue-type' | 'bfactor';

export interface ViewerSettings {
  representation: RepresentationType;
  colorMode: ColorMode;
  showHBonds: boolean;
  showContacts: boolean;
  hiddenChains: Set<string>;
  highlightMutation: boolean;
}

export type AppTab = 'load' | 'mutate' | 'compare' | 'metrics';
