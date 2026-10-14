/**
 * LoadPanel.tsx — Structure Ingestion & Catalog Component
 *
 * Implements:
 *  - Pure black & lime design system (zero blue)
 *  - Curated GOLD standard benchmark complexes from project data
 *  - PDB ID fetch from RCSB with instant validation
 *  - PDB / mmCIF file upload with clean dropzone
 *  - Chain classification & topology readout
 */

import { useState, useRef } from 'react';
import { Upload, Hash, BookOpen, ChevronDown, ChevronRight, Check, AlertCircle, FileCode } from 'lucide-react';
import { api, extractErrorMessage, DEFAULT_EXAMPLES } from '../api/client';
import type { StructureLoadResult, ExamplePair, ChainInfo } from '../types/api';

interface Props {
  examples: ExamplePair[];
  onLoad: (result: StructureLoadResult, example?: ExamplePair | null) => void;
  isLoading: boolean;
  setIsLoading: (v: boolean) => void;
}

function ChainPill({ chain }: { chain: ChainInfo }) {
  const isProtein = chain.chain_type === 'protein';
  return (
    <div
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 5,
        padding: '3px 8px',
        borderRadius: 'var(--radius-xs)',
        fontSize: 10,
        fontFamily: 'var(--font-mono)',
        border: `1px solid ${isProtein ? 'var(--border-default)' : 'var(--border-amber)'}`,
        background: isProtein ? 'var(--bg-surface)' : 'var(--accent-amber-dim)',
        color: isProtein ? 'var(--text-primary)' : 'var(--accent-amber)',
      }}
    >
      <span style={{ fontWeight: 700 }}>{chain.chain_id}</span>
      <span style={{ color: 'var(--text-muted)', fontSize: 9 }}>
        {chain.chain_type.toUpperCase()} · {chain.n_residues} {isProtein ? 'res' : 'nt'}
      </span>
    </div>
  );
}

export default function LoadPanel({ examples, onLoad, isLoading, setIsLoading }: Props) {
  const [tab, setTab] = useState<'example' | 'pdb-id' | 'file'>('example');
  const [pdbIdInput, setPdbIdInput] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [loadedSummary, setLoadedSummary] = useState<StructureLoadResult | null>(null);
  const [showChains, setShowChains] = useState(true);
  const fileRef = useRef<HTMLInputElement>(null);

  async function handleFetchPdb() {
    const id = pdbIdInput.trim().toUpperCase();
    if (!id || id.length < 4) {
      setError('Enter a valid 4-character PDB ID (e.g. 3QNO)');
      return;
    }
    setError(null);
    setIsLoading(true);
    setLoadedSummary(null);
    try {
      const result = await api.fetchStructure(id);
      setLoadedSummary(result);
      onLoad(result, null);
    } catch (e) {
      setError(extractErrorMessage(e));
    } finally {
      setIsLoading(false);
    }
  }

  async function handleFileUpload(file: File) {
    setError(null);
    setIsLoading(true);
    setLoadedSummary(null);
    try {
      const result = await api.uploadStructure(file);
      setLoadedSummary(result);
      onLoad(result, null);
    } catch (e) {
      setError(extractErrorMessage(e));
    } finally {
      setIsLoading(false);
    }
  }

  async function handleExample(ex: ExamplePair) {
    setError(null);
    setIsLoading(true);
    setLoadedSummary(null);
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
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* ── Mode Tabs ── */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(3, 1fr)',
          background: 'var(--bg-pure)',
          border: '1px solid var(--border-dim)',
          borderRadius: 'var(--radius-xs)',
          padding: 2,
        }}
      >
        {(['example', 'pdb-id', 'file'] as const).map((t) => {
          const isActive = tab === t;
          return (
            <button
              key={t}
              onClick={() => { setTab(t); setError(null); }}
              style={{
                background: isActive ? 'var(--bg-surface)' : 'transparent',
                color: isActive ? 'var(--accent-lime)' : 'var(--text-muted)',
                border: 'none',
                borderRadius: 'var(--radius-xs)',
                padding: '6px 4px',
                fontFamily: 'var(--font-mono)',
                fontSize: 10,
                fontWeight: 700,
                letterSpacing: '0.05em',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 5,
                transition: 'all 0.12s',
              }}
            >
              {t === 'example' && <><BookOpen size={11} /> Benchmark</>}
              {t === 'pdb-id' && <><Hash size={11} /> PDB ID</>}
              {t === 'file' && <><Upload size={11} /> Upload</>}
            </button>
          );
        })}
      </div>

      {/* ── 1. Benchmark Examples ── */}
      {tab === 'example' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div className="label-micro" style={{ marginBottom: 2 }}>
            Curated Structural Complexes (N=303 GOLD Benchmark)
          </div>
          {(examples && examples.length > 0 ? examples : DEFAULT_EXAMPLES).map((ex) => (
            <button
              key={ex.pair_id}
              className="btn-outline"
              disabled={isLoading}
              onClick={() => handleExample(ex)}
              style={{
                width: '100%',
                padding: '9px 10px',
                borderRadius: 'var(--radius-xs)',
                textAlign: 'left',
                display: 'flex',
                flexDirection: 'column',
                gap: 4,
                cursor: 'pointer',
                transition: 'all 0.12s',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 700, color: 'var(--text-primary)' }}>
                    {ex.WT_PDB}
                  </span>
                  <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>→</span>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--accent-lime)', fontWeight: 600 }}>
                    {ex.mutation_string}
                  </span>
                </div>
                <span className="badge-tech badge-gold">{ex.quality_tier}</span>
              </div>
              <div style={{ fontSize: 10, color: 'var(--text-secondary)', display: 'flex', justifyContent: 'space-between' }}>
                <span>{ex.description}</span>
                <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>{ex.protein_family}</span>
              </div>
            </button>
          ))}
          <p style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 4 }}>
            Loads native crystal coordinates from the validated benchmark. Mutation parameters pre-populate in the Mutation panel.
          </p>
        </div>
      )}

      {/* ── 2. Direct PDB ID Fetch ── */}
      {tab === 'pdb-id' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="label-micro">RCSB Worldwide PDB Repository Query</div>
          <div style={{ display: 'flex', gap: 6 }}>
            <input
              className="input-technical"
              placeholder="e.g. 3QNO, 1NK0, 2HDD"
              maxLength={6}
              value={pdbIdInput}
              onChange={(e) => setPdbIdInput(e.target.value.toUpperCase())}
              onKeyDown={(e) => e.key === 'Enter' && handleFetchPdb()}
              style={{ textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 600 }}
            />
            <button
              className="btn btn-lime"
              disabled={isLoading || !pdbIdInput.trim()}
              onClick={handleFetchPdb}
              style={{ padding: '0 16px' }}
            >
              {isLoading ? <span className="spinner-lime" style={{ borderTopColor: '#000' }} /> : 'FETCH'}
            </button>
          </div>
          <p style={{ fontSize: 10, color: 'var(--text-muted)' }}>
            Retrieves authoritative crystallographic coordinates from <code>files.rcsb.org</code>. BioPython parses chain boundaries and nucleic stoichiometry server-side.
          </p>
        </div>
      )}

      {/* ── 3. File Upload ── */}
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
            onClick={() => fileRef.current?.click()}
            disabled={isLoading}
            style={{
              height: 84,
              background: 'var(--bg-pure)',
              border: '1px dashed var(--border-default)',
              borderRadius: 'var(--radius-xs)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 6,
              cursor: 'pointer',
              color: 'var(--text-secondary)',
              transition: 'border-color 0.15s',
            }}
            onMouseEnter={(e) => (e.currentTarget.style.borderColor = 'var(--accent-lime)')}
            onMouseLeave={(e) => (e.currentTarget.style.borderColor = 'var(--border-default)')}
          >
            <Upload size={18} style={{ color: 'var(--accent-lime)' }} />
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 600 }}>
              {isLoading ? 'Parsing atomic coordinates…' : 'SELECT PDB / mmCIF FILE'}
            </span>
            <span style={{ fontSize: 9, color: 'var(--text-muted)' }}>Maximum file size: 50 MB</span>
          </button>
        </div>
      )}

      {/* ── Error Banner ── */}
      {error && (
        <div
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: 6,
            background: 'var(--accent-red-dim)',
            border: '1px solid var(--border-red)',
            borderRadius: 'var(--radius-xs)',
            padding: '8px 10px',
          }}
        >
          <AlertCircle size={14} style={{ color: 'var(--accent-red)', flexShrink: 0, marginTop: 1 }} />
          <span style={{ fontSize: 11, color: 'var(--accent-red)', fontFamily: 'var(--font-mono)' }}>{error}</span>
        </div>
      )}

      {/* ── Loaded Structure Summary ── */}
      {loadedSummary && !error && (
        <div
          style={{
            background: 'var(--bg-panel-elevated)',
            border: '1px solid var(--border-dim)',
            borderRadius: 'var(--radius-xs)',
            padding: '10px',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--accent-lime)' }} />
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, fontWeight: 700, color: 'var(--text-primary)' }}>
                {loadedSummary.pdb_id || loadedSummary.filename}
              </span>
            </div>
            <span className="badge-tech badge-neutral">
              {loadedSummary.summary.total_atoms.toLocaleString()} ATOMS
            </span>
          </div>

          <button
            style={{
              background: 'none',
              border: 'none',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
              fontSize: 10,
              fontFamily: 'var(--font-mono)',
              display: 'flex',
              alignItems: 'center',
              gap: 4,
              padding: 0,
              marginBottom: 6,
            }}
            onClick={() => setShowChains(!showChains)}
          >
            {showChains ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
            <span>Topology: {loadedSummary.summary.chains.length} Chains Detected</span>
          </button>

          {showChains && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 4 }}>
              {loadedSummary.summary.chains.map((c) => (
                <ChainPill key={c.chain_id} chain={c} />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
