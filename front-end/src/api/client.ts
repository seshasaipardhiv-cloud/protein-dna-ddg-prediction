import axios from 'axios';
import type {
  StructureLoadResult,
  PredictionResult,
  ValidationResult,
  ExamplePair,
  ModelStatusResult,
  InteractionsResult,
  MutationRequestPayload,
} from '../types/api';

const BASE = '/api';

const http = axios.create({ baseURL: BASE, timeout: 30000 });

export const api = {
  async fetchStructure(pdbId: string): Promise<StructureLoadResult> {
    const { data } = await http.get(`/structure/fetch/${pdbId.toUpperCase()}`);
    return data;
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
    const { data } = await http.get('/examples');
    return data.examples;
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
