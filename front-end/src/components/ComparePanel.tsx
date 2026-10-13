/**
 * ComparePanel.tsx — Wild-Type vs Mutant Structural Superposition
 *
 * Implements:
 *  - Pure black & lime design system (zero blue)
 *  - Comparison against experimentally determined mutant structures
 *  - Clear scientific disclosure of global rigid-body vs local deformation alignment
 */

import { useState } from 'react';
import { GitCompare, AlertCircle, Info, Check } from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import type { StructureLoadResult } from '../types/api';

interface Props {
  wtStructure: StructureLoadResult | null;
  onLoadMutant: (result: StructureLoadResult) => void;
}

export default function ComparePanel({ wtStructure, onLoadMutant }: Props) {
  const [mutPdbId, setMutPdbId] = useState('');
  const [mutResult, setMutResult] = useState<StructureLoadResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadMutant() {
    const id = mutPdbId.trim().toUpperCase();
    if (!id || id.length < 4) {
      setError('Enter a valid 4-character PDB ID (e.g. 3NCI, 2HOS)');
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const result = await api.fetchStructure(id);
      setMutResult(result);
      onLoadMutant(result);
    } catch (e) {
      setError(extractErrorMessage(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* ── Scientific Disclosure Notice ── */}
      <div
        style={{
          background: 'var(--bg-pure)',
          border: '1px solid var(--border-dim)',
          borderRadius: 'var(--radius-xs)',
          padding: '10px 12px',
          fontSize: 10,
          color: 'var(--text-secondary)',
          lineHeight: 1.5,
          fontFamily: 'var(--font-mono)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 5, color: 'var(--accent-lime)', marginBottom: 4, fontWeight: 700 }}>
          <Info size={12} />
          <span>EXPERIMENTAL SUPERPOSITION DIRECTIVE</span>
        </div>
        Comparison mode loads verified <strong>experimentally determined crystal structures</strong> for superposition.
        Predicted perturbations are mathematical overlays on the wild-type reference — no synthetic coordinates are fabricated.
      </div>

      {/* ── WT Reference Status ── */}
      <div
        style={{
          background: 'var(--bg-panel-elevated)',
          border: '1px solid var(--border-dim)',
          borderRadius: 'var(--radius-xs)',
          padding: '8px 10px',
        }}
      >
        <div className="label-micro" style={{ marginBottom: 4 }}>Wild-Type Reference</div>
        {wtStructure ? (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 700, color: 'var(--accent-lime)' }}>
              {wtStructure.pdb_id || wtStructure.filename}
            </span>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>
              {wtStructure.summary.total_atoms.toLocaleString()} atoms · {wtStructure.summary.chains.length} chains
            </span>
          </div>
        ) : (
          <span style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
            No wild-type complex loaded.
          </span>
        )}
      </div>

      {/* ── Mutant Query Input ── */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        <label className="label-micro">Target Mutant PDB Identifier</label>
        <div style={{ display: 'flex', gap: 6 }}>
          <input
            className="input-technical"
            placeholder="e.g. 3NCI (mutant of 3QNO)"
            maxLength={6}
            value={mutPdbId}
            onChange={(e) => setMutPdbId(e.target.value.toUpperCase())}
            onKeyDown={(e) => e.key === 'Enter' && loadMutant()}
            disabled={!wtStructure}
            style={{ textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 600 }}
          />
          <button
            className="btn btn-lime"
            disabled={loading || !wtStructure || !mutPdbId.trim()}
            onClick={loadMutant}
            style={{ padding: '0 14px' }}
          >
            {loading ? <span className="spinner-lime" style={{ borderTopColor: '#000' }} /> : <><GitCompare size={12} /> ALIGN</>}
          </button>
        </div>
      </div>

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

      {/* ── Mutant Superposition Metadata ── */}
      {mutResult && (
        <div
          style={{
            background: 'var(--bg-panel-elevated)',
            border: '1px solid var(--border-default)',
            borderRadius: 'var(--radius-xs)',
            padding: '10px 12px',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <span className="label-micro" style={{ color: 'var(--accent-amber)' }}>
              Mutant Superposition Mounted
            </span>
            <span className="badge-tech badge-gold">{mutResult.pdb_id}</span>
          </div>

          <div className="data-row">
            <span className="data-label">Mutant Atom Count</span>
            <span className="data-value">{mutResult.summary.total_atoms.toLocaleString()}</span>
          </div>
          <div className="data-row">
            <span className="data-label">Alignment Scope</span>
            <span className="data-value" style={{ color: 'var(--accent-lime)' }}>Kabsch Global Cα</span>
          </div>

          <div
            style={{
              marginTop: 10,
              padding: '8px',
              background: 'var(--bg-pure)',
              border: '1px solid var(--border-dim)',
              borderRadius: 'var(--radius-xs)',
              fontSize: 10,
              color: 'var(--text-muted)',
              fontFamily: 'var(--font-mono)',
              lineHeight: 1.4,
            }}
          >
            Global rigid-body displacement has been aligned. Local interface conformational deformation around the mutation site is displayed in the 3D molecular viewport.
          </div>
        </div>
      )}
    </div>
  );
}
