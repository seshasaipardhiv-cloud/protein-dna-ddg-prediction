/**
 * LoadPanel.tsx — Structure loading panel
 * Supports: PDB ID fetch, PDB file upload, mmCIF file upload, example selection
 */

import { useState, useRef } from 'react';
import { Upload, Link, FlaskConical, ChevronDown, ChevronRight, CheckCircle, AlertCircle } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import type { StructureLoadResult, ExamplePair, ChainInfo } from '../types/api';

interface Props {
  examples: ExamplePair[];
  onLoad: (result: StructureLoadResult, example?: ExamplePair | null) => void;
  isLoading: boolean;
  setIsLoading: (v: boolean) => void;
}

function ChainBadge({ chain }: { chain: ChainInfo }) {
  const color = chain.chain_type === 'protein' ? 'var(--accent-cyan)' : 'var(--accent-orange)';
  const bg = chain.chain_type === 'protein' ? 'rgba(0,212,255,0.08)' : 'rgba(255,136,0,0.08)';
  const border = chain.chain_type === 'protein' ? 'rgba(0,212,255,0.25)' : 'rgba(255,136,0,0.25)';
  return (
    <div style={{
      display: 'inline-flex', alignItems: 'center', gap: 5, padding: '3px 8px',
      borderRadius: 4, fontSize: 11, border: `1px solid ${border}`, background: bg, color,
    }}>
      <span style={{ fontWeight: 700 }}>{chain.chain_id}</span>
      <span style={{ color: 'var(--text-muted)', fontSize: 10 }}>
        {chain.chain_type.toUpperCase()} · {chain.n_residues} res
      </span>
    </div>
  );
}

export default function LoadPanel({ examples, onLoad, isLoading, setIsLoading }: Props) {
  const [tab, setTab] = useState<'pdb-id' | 'file' | 'example'>('example');
  const [pdbIdInput, setPdbIdInput] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [loadedSummary, setLoadedSummary] = useState<StructureLoadResult | null>(null);
  const [showChains, setShowChains] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  async function handleFetchPdb() {
    const id = pdbIdInput.trim().toUpperCase();
    if (!id || id.length < 4) { setError('Enter a valid 4-character PDB ID'); return; }
    setError(null); setIsLoading(true); setLoadedSummary(null);
    try {
      const result = await api.fetchStructure(id);
      setLoadedSummary(result);
      onLoad(result);
    } catch (e) {
      setError(extractErrorMessage(e));
    } finally {
      setIsLoading(false);
    }
  }

  async function handleFileUpload(file: File) {
    setError(null); setIsLoading(true); setLoadedSummary(null);
    try {
      const result = await api.uploadStructure(file);
      setLoadedSummary(result);
      onLoad(result);
    } catch (e) {
      setError(extractErrorMessage(e));
    } finally {
      setIsLoading(false);
    }
  }

  async function handleExample(ex: ExamplePair) {
    setError(null); setIsLoading(true); setLoadedSummary(null);
    try {
      const result = await api.fetchStructure(ex.WT_PDB);
      setLoadedSummary(result);
      onLoad(result, ex);
    } catch (e) {
      setError(extractErrorMessage(e));
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <div>
      {/* Tab bar */}
      <div style={{ display: 'flex', gap: 4, marginBottom: 12 }}>
        {(['example', 'pdb-id', 'file'] as const).map((t) => (
          <button
            key={t}
            className={`btn ${tab === t ? 'btn-primary' : 'btn-ghost'}`}
            style={{ flex: 1, justifyContent: 'center', fontSize: 11 }}
            onClick={() => { setTab(t); setError(null); }}
          >
            {t === 'example' && <><FlaskConical size={12} />Examples</>}
            {t === 'pdb-id' && <><Link size={12} />PDB ID</>}
            {t === 'file' && <><Upload size={12} />Upload</>}
          </button>
        ))}
      </div>

      {/* Example picker */}
      {tab === 'example' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {examples.map((ex) => (
            <button
              key={ex.pair_id}
              className="btn btn-ghost"
              disabled={isLoading}
              onClick={() => handleExample(ex)}
              style={{ justifyContent: 'flex-start', textAlign: 'left', height: 'auto', padding: '8px 10px', flexDirection: 'column', alignItems: 'flex-start', gap: 3 }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontWeight: 700, color: 'var(--accent-cyan)', fontFamily: 'monospace', fontSize: 13 }}>{ex.WT_PDB}</span>
                <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>→</span>
                <span style={{ fontSize: 11, color: 'var(--text-secondary)', fontFamily: 'monospace' }}>{ex.mutation_string}</span>
                <span className={`badge badge-${ex.quality_tier.toLowerCase()}`} style={{ marginLeft: 'auto' }}>{ex.quality_tier}</span>
              </div>
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{ex.description}</span>
            </button>
          ))}
          <p style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 4 }}>
            Loads wild-type structure. Mutation can be entered in the Mutation panel.
          </p>
        </div>
      )}

      {/* PDB ID fetch */}
      {tab === 'pdb-id' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="form-field">
            <label className="form-label">PDB Identifier</label>
            <input
              className={`input mono ${error ? 'error' : ''}`}
              placeholder="e.g. 3QNO"
              maxLength={6}
              value={pdbIdInput}
              onChange={(e) => setPdbIdInput(e.target.value.toUpperCase())}
              onKeyDown={(e) => e.key === 'Enter' && handleFetchPdb()}
              style={{ textTransform: 'uppercase' }}
            />
          </div>
          <button className="btn btn-primary" disabled={isLoading} onClick={handleFetchPdb}>
            {isLoading ? <><span className="spinner" />Fetching…</> : <>Fetch from RCSB</>}
          </button>
          <p style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Fetches real atomic coordinates from <strong style={{ color: 'var(--text-secondary)' }}>rcsb.org</strong>. Requires internet access.
          </p>
        </div>
      )}

      {/* File upload */}
      {tab === 'file' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <input
            ref={fileRef}
            type="file"
            accept=".pdb,.ent,.cif,.mmcif"
            style={{ display: 'none' }}
            onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFileUpload(f); }}
          />
          <button
            className="btn btn-ghost"
            disabled={isLoading}
            onClick={() => fileRef.current?.click()}
            style={{ height: 72, flexDirection: 'column', gap: 6, border: '1px dashed var(--border-glow)' }}
          >
            <Upload size={20} style={{ color: 'var(--accent-cyan)' }} />
            <span style={{ fontSize: 12 }}>{isLoading ? 'Parsing…' : 'Click to select PDB / mmCIF file'}</span>
          </button>
          <p style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Supports <strong style={{ color: 'var(--text-secondary)' }}>.pdb · .ent · .cif · .mmcif</strong> — max 50 MB. Parsed server-side with BioPython.
          </p>
        </div>
      )}

      {/* Error */}
      {error && (
        <div style={{ marginTop: 10, display: 'flex', alignItems: 'flex-start', gap: 6 }}>
          <AlertCircle size={14} style={{ color: 'var(--accent-red)', flexShrink: 0, marginTop: 1 }} />
          <span style={{ fontSize: 12, color: 'var(--accent-red)' }}>{error}</span>
        </div>
      )}

      {/* Loaded summary */}
      {loadedSummary && !error && (
        <div style={{ marginTop: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8 }}>
            <CheckCircle size={14} style={{ color: 'var(--accent-green)' }} />
            <span style={{ fontSize: 12, color: 'var(--accent-green)', fontWeight: 600 }}>
              {loadedSummary.pdb_id || loadedSummary.filename} loaded
            </span>
            <span style={{ fontSize: 11, color: 'var(--text-muted)', marginLeft: 'auto' }}>
              {loadedSummary.summary.total_atoms.toLocaleString()} atoms
            </span>
          </div>

          <button
            style={{ background: 'none', border: 'none', color: 'var(--text-secondary)', cursor: 'pointer', fontSize: 11, display: 'flex', alignItems: 'center', gap: 4, padding: 0 }}
            onClick={() => setShowChains(!showChains)}
          >
            {showChains ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            {loadedSummary.summary.chains.length} chains detected
          </button>

          {showChains && (
            <div style={{ marginTop: 6, display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {loadedSummary.summary.chains.map((c) => (
                <ChainBadge key={c.chain_id} chain={c} />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
