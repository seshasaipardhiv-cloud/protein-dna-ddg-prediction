import axios from 'axios';
import type {
  StructureLoadResult,
  PredictionResult,
  ValidationResult,
  ExamplePair,
  ModelStatusResult,
  InteractionsResult,
  MutationRequestPayload,
  ChainInfo,
} from '../types/api';

export const DEFAULT_EXAMPLES: ExamplePair[] = [
  {
    pair_id: 'S19_3QNO_3NCI',
    WT_PDB: '3QNO',
    MUT_PDB: '3NCI',
    mutation_string: 'A567Y',
    protein_family: 'Polymerase',
    chain: 'A',
    resseq: 567,
    orig: 'A',
    mut: 'Y',
    quality_tier: 'GOLD',
    description: 'Pol β A567Y (Polymerase, GOLD, 1.88 Å)',
  },
  {
    pair_id: 'S19_2HDD_2HOS',
    WT_PDB: '2HDD',
    MUT_PDB: '2HOS',
    mutation_string: 'I45V',
    protein_family: 'Homeodomain',
    chain: 'A',
    resseq: 45,
    orig: 'I',
    mut: 'V',
    quality_tier: 'GOLD',
    description: 'Homeodomain I45V (GOLD, 1.90 Å)',
  },
  {
    pair_id: 'S19_1NK0_1L5U',
    WT_PDB: '1NK0',
    MUT_PDB: '1L5U',
    mutation_string: 'D598A',
    protein_family: 'Polymerase',
    chain: 'A',
    resseq: 598,
    orig: 'D',
    mut: 'A',
    quality_tier: 'GOLD',
    description: 'Pol β D598A (Polymerase, GOLD, 1.70 Å)',
  },
  {
    pair_id: 'S19_4KLD_2FMP',
    WT_PDB: '4KLD',
    MUT_PDB: '2FMP',
    mutation_string: 'R258A',
    protein_family: 'Polymerase',
    chain: 'A',
    resseq: 258,
    orig: 'R',
    mut: 'A',
    quality_tier: 'GOLD',
    description: 'Pol β R258A (Polymerase, GOLD, 1.92 Å)',
  },
];

// Support VITE_API_BASE_URL (standard) or VITE_API_URL or automatic detection on Render static site
const defaultRemoteApi =
  typeof window !== 'undefined' && window.location.hostname.includes('onrender.com')
    ? 'https://pdna-backend2.onrender.com'
    : '';

const envApiUrl = (import.meta.env.VITE_API_BASE_URL || import.meta.env.VITE_API_URL || defaultRemoteApi || '').trim();
const BASE = envApiUrl
  ? `${envApiUrl.replace(/\/+$/, '')}/api`
  : '/api';

const http = axios.create({ baseURL: BASE, timeout: 45000 });

// Fallback client-side PDB parser when backend is spinning up or offline
const DNA_BASES = new Set(['DA', 'DT', 'DC', 'DG', 'DU', 'A', 'T', 'C', 'G', 'U']);

function parsePdbDirect(pdbText: string, pdbId: string): StructureLoadResult {
  const chainMap = new Map<string, { resseqs: Set<number>; isDna: boolean; nAtoms: number; residues: Array<{ resname: string; resseq: number; icode: string; one_letter: string; n_atoms: number }> }>();
  let totalAtoms = 0;

  for (const line of pdbText.split('\n')) {
    if (line.startsWith('ATOM  ') || line.startsWith('HETATM')) {
      const chainId = line.substring(21, 22).trim() || 'A';
      const resName = line.substring(17, 20).trim();
      const resSeqStr = line.substring(22, 26).trim();
      const resSeq = parseInt(resSeqStr, 10);
      const isDna = DNA_BASES.has(resName.toUpperCase());

      if (!isNaN(resSeq)) {
        totalAtoms++;
        if (!chainMap.has(chainId)) {
          chainMap.set(chainId, { resseqs: new Set(), isDna, nAtoms: 0, residues: [] });
        }
        const ch = chainMap.get(chainId)!;
        ch.nAtoms++;
        if (!ch.resseqs.has(resSeq)) {
          ch.resseqs.add(resSeq);
          ch.residues.push({
            resname: resName,
            resseq: resSeq,
            icode: '',
            one_letter: resName.length === 1 ? resName : (resName[0] || 'X'),
            n_atoms: 1,
          });
        }
      }
    }
  }

  const chains: ChainInfo[] = Array.from(chainMap.entries()).map(([chainId, info]) => ({
    chain_id: chainId,
    chain_type: info.isDna ? 'dna' : 'protein',
    n_residues: info.resseqs.size,
    residues: info.residues,
  }));

  return {
    pdb_id: pdbId,
    pdb_text: pdbText,
    summary: {
      chains,
      total_atoms: totalAtoms,
      n_models: 1,
    },
  };
}

export const api = {
  async fetchStructure(pdbId: string): Promise<StructureLoadResult> {
    const id = pdbId.trim().toUpperCase();
    try {
      const { data } = await http.get(`/structure/fetch/${id}`);
      return data;
    } catch (backendError) {
      console.warn(`Backend /structure/fetch/${id} failed, fetching direct from RCSB...`, backendError);
      try {
        const res = await fetch(`https://files.rcsb.org/download/${id}.pdb`);
        if (!res.ok) throw backendError;
        const text = await res.text();
        return parsePdbDirect(text, id);
      } catch {
        throw backendError;
      }
    }
  },

  async uploadStructure(file: File): Promise<StructureLoadResult> {
    const form = new FormData();
    form.append('file', file);
    const { data } = await http.post('/structure/upload', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 60000,
    });
    return data;
  },

  async getExamples(): Promise<ExamplePair[]> {
    try {
      const { data } = await http.get('/examples');
      if (data?.examples && data.examples.length > 0) {
        return data.examples;
      }
      return DEFAULT_EXAMPLES;
    } catch {
      return DEFAULT_EXAMPLES;
    }
  },

  async computeInteractions(params: {
    pdb_id?: string;
    pdb_text?: string;
    max_contact_dist?: number;
    max_hbond_dist?: number;
  }): Promise<InteractionsResult> {
    const { data } = await http.post('/structure/interactions', null, {
      params,
      timeout: 60000,
    });
    return data;
  },

  async validateMutation(params: {
    pdb_id?: string;
    pdb_text?: string;
    mutation_type: 'protein' | 'dna';
    chain: string;
    resseq: number;
    orig_code: string;
    new_code: string;
    icode?: string;
  }): Promise<ValidationResult> {
    const { data } = await http.post('/mutation/validate', null, {
      params: {
        pdb_id: params.pdb_id,
        pdb_text: params.pdb_text,
        mutation_type: params.mutation_type,
        chain: params.chain,
        resseq: params.resseq,
        orig_code: params.orig_code,
        new_code: params.new_code,
        icode: params.icode || '',
      },
    });
    return data;
  },

  async predict(payload: {
    pdb_id?: string;
    pdb_content?: string;
    mutation: MutationRequestPayload;
  }): Promise<PredictionResult> {
    const { data } = await http.post('/predict', payload, { timeout: 60000 });
    return data;
  },

  async getModelStatus(): Promise<ModelStatusResult> {
    const { data } = await http.get('/models/status');
    return data;
  },

  async getBenchmarkSummary(): Promise<{ rows: Record<string, unknown>[]; n_rows: number }> {
    const { data } = await http.get('/benchmark/summary');
    return data;
  },

  async health(): Promise<{ status: string }> {
    const { data } = await http.get('/health');
    return data;
  },
};

export function isAxiosError(e: unknown): e is import('axios').AxiosError {
  return axios.isAxiosError(e);
}

export function extractErrorMessage(e: unknown): string {
  if (isAxiosError(e)) {
    const detail = (e.response?.data as Record<string, unknown>)?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return detail.map((d) => (d as Record<string, unknown>).msg).join('; ');
    return e.message;
  }
  if (e instanceof Error) return e.message;
  return String(e);
}
