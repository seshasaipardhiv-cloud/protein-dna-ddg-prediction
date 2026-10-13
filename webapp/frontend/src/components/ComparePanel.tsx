/**
 * ComparePanel.tsx — Wild-type vs mutant structure comparison
 */

import { useState } from 'react';
import { GitCompare, AlertCircle, Info } from 'lucide-react';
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
    if (!id || id.length < 4) { setError('Enter a valid PDB ID'); return; }
    setError(null); setLoading(true);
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
    <div>
      <div className="info-box" style={{ marginBottom: 12 }}>
        <Info size={12} style={{ display: 'inline', marginRight: 5 }} />
        Comparison mode loads a second structure (mutant) and aligns it to the wild-type.
        Only <strong>experimentally determined mutant structures</strong> are supported here.
        Predicted metrics from the Mutation panel are overlays on the WT structure —
        no fabricated mutant coordinates are generated.
      </div>

      <div className="form-field">
        <label className="form-label">Wild-type (loaded)</label>
        {wtStructure
          ? <div style={{ fontFamily: 'monospace', fontSize: 13, color: 'var(--accent-cyan)', padding: '6px 0' }}>
              {wtStructure.pdb_id || wtStructure.filename}
              <span style={{ fontSize: 10, color: 'var(--text-muted)', marginLeft: 8 }}>
                {wtStructure.summary.total_atoms.toLocaleString()} atoms
              </span>
            </div>
          : <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Load a structure first</div>
        }
      </div>

      <div className="sep" />

      <div className="form-field">
        <label className="form-label">Mutant PDB ID</label>
        <input
          className="input mono"
          placeholder="e.g. 3NCI"
          maxLength={6}
          value={mutPdbId}
          onChange={(e) => setMutPdbId(e.target.value.toUpperCase())}
          onKeyDown={(e) => e.key === 'Enter' && loadMutant()}
          disabled={!wtStructure}
        />
      </div>

      <button className="btn btn-primary" disabled={loading || !wtStructure} onClick={loadMutant}
        style={{ width: '100%', justifyContent: 'center' }}>
        {loading
          ? <><span className="spinner" />Loading mutant…</>
          : <><GitCompare size={13} />Load Mutant Structure</>
        }
      </button>

      {error && (
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 6, marginTop: 8 }}>
          <AlertCircle size={14} style={{ color: 'var(--accent-red)', flexShrink: 0, marginTop: 1 }} />
          <span style={{ fontSize: 12, color: 'var(--accent-red)' }}>{error}</span>
        </div>
      )}

      {mutResult && (
        <div style={{ marginTop: 12 }}>
          <div className="section-title">Mutant Loaded</div>
          <div style={{ fontFamily: 'monospace', color: 'var(--accent-orange)' }}>{mutResult.pdb_id}</div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
            {mutResult.summary.total_atoms.toLocaleString()} atoms ·{' '}
            {mutResult.summary.chains.length} chains
          </div>

          <div className="warn-box" style={{ marginTop: 10 }}>
            <AlertCircle size={12} style={{ display: 'inline', marginRight: 5 }} />
            The alignment shown here is a global superposition. Local conformational differences
            near the mutation site require Kabsch alignment restricted to the interface region —
            available in the model predictions. This structure is experimentally determined and
            is <strong>not</strong> a model prediction.
          </div>

          {/* Show chain comparison */}
          <div style={{ marginTop: 10 }}>
            <div className="section-title">Chain Comparison</div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <div>
                <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>Wild-type</div>
                {wtStructure?.summary.chains.map((c) => (
                  <div key={c.chain_id} style={{ fontSize: 11, color: c.chain_type === 'protein' ? 'var(--accent-cyan)' : 'var(--accent-orange)', padding: '2px 0' }}>
                    {c.chain_id}: {c.n_residues} res ({c.chain_type})
                  </div>
                ))}
              </div>
              <div>
                <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>Mutant</div>
                {mutResult.summary.chains.map((c) => (
                  <div key={c.chain_id} style={{ fontSize: 11, color: c.chain_type === 'protein' ? 'var(--accent-magenta)' : 'var(--accent-yellow)', padding: '2px 0' }}>
                    {c.chain_id}: {c.n_residues} res ({c.chain_type})
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
