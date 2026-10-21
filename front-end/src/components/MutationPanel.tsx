/**
 * MutationPanel.tsx — High-Precision Mutation Engine & Canonical Metrics Panel
 *
 * Implements:
 *  - Pure black & electric lime design system (zero blue)
 *  - State progression: READY → VALIDATED → ANALYZING → RESULTS READY
 *  - Dual-mode mutation workflow: Protein Mutation vs DNA Substitution
 *  - Prominent ANALYZE PERTURBATION CTA in electric lime (#D7FF3F)
 *  - Grouped scientific metric rows covering all 9 canonical target categories
 *  - Specialist model consensus & calibrated uncertainty (±σ) in warm amber
 *  - Clean chemical property delta tables and interface geometry readouts
 */

import { useState, useEffect } from 'react';
import {
  Zap,
  Dna,
  ChevronDown,
  ChevronRight,
  AlertCircle,
  CheckCircle2,
  Sliders,
  Sparkles,
  Info,
  CornerDownRight,
  Database,
} from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import type { StructureLoadResult, PredictionResult, ExamplePair } from '../types/api';

const AA_LIST = 'ACDEFGHIKLMNPQRSTVWY'.split('');
const DNA_BASES = ['A', 'T', 'C', 'G'];
const AA3TO1: Record<string, string> = {
  ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C',
  GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I',
  LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P',
  SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V',
};

interface Props {
  structure: StructureLoadResult | null;
  activeExample?: ExamplePair | null;
  targetedSelection?: { chain: string; resseq: number; resname: string } | null;
  onMutationHighlight: (chain: string, resseq: number, show: boolean) => void;
  onFocusResidue: (chain: string, resseq: number) => void;
}

function ScientificMetricRow({
  label,
  value,
  unit,
  provenance,
  uncertainty,
  deltaDir,
  modelName,
}: {
  label: string;
  value: number | null | undefined;
  unit?: string;
  provenance: 'experimental' | 'specialist' | 'model' | 'phase3';
  uncertainty?: number | null;
  deltaDir?: 'positive' | 'negative' | 'neutral';
  modelName?: string;
}) {
  if (value == null) return null;

  const valueColor =
    deltaDir === 'positive'
      ? 'var(--accent-lime)'
      : deltaDir === 'negative'
      ? 'var(--accent-red)'
      : 'var(--text-primary)';

  const badgeClass =
    provenance === 'experimental'
      ? 'badge-gold'
      : provenance === 'phase3'
      ? 'badge-lime'
      : provenance === 'specialist'
      ? 'badge-lime'
      : 'badge-neutral';

  const badgeLabel =
    provenance === 'experimental'
      ? 'EXP'
      : provenance === 'phase3'
      ? 'P3-ML'
      : provenance === 'specialist'
      ? 'SPEC'
      : 'MDL';

  return (
    <div className="data-row" title={modelName ? `Model: ${modelName}` : undefined}>
      <div style={{ display: 'flex', flexDirection: 'column' }}>
        <span className="data-label">{label}</span>
        {modelName && (
          <span style={{ fontSize: 8, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
            {modelName.split('(')[0].trim()}
          </span>
        )}
      </div>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
        <span className="data-value" style={{ color: valueColor, fontSize: 12 }}>
          {value > 0 ? '+' : ''}
          {typeof value === 'number' ? value.toFixed(3) : value}
          {unit && <span style={{ fontSize: 9, color: 'var(--text-muted)', marginLeft: 3 }}>{unit}</span>}
        </span>
        {uncertainty != null && (
          <span
            style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--accent-amber)' }}
            title="Calibrated standard error (1σ)"
          >
            ±{uncertainty.toFixed(3)}
          </span>
        )}
        <span className={`badge-tech ${badgeClass}`} style={{ fontSize: 8 }}>
          {badgeLabel}
        </span>
      </div>
    </div>
  );
}

export default function MutationPanel({
  structure,
  activeExample,
  targetedSelection,
  onMutationHighlight,
  onFocusResidue,
}: Props) {
  const [mutationType, setMutationType] = useState<'protein' | 'dna'>('protein');
  const [chain, setChain] = useState('A');
  const [resseq, setResseq] = useState('');
  const [origCode, setOrigCode] = useState('');
  const [newCode, setNewCode] = useState('');
  const [icode, setIcode] = useState('');

  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const [showSpecialists, setShowSpecialists] = useState(true);
  const [showContext, setShowContext] = useState(false);
  const [showChemistry, setShowChemistry] = useState(false);

  const chains = structure?.summary.chains ?? [];
  const proteinChains = chains.filter((c) => c.chain_type === 'protein');
  const dnaChains = chains.filter((c) => c.chain_type === 'dna');

  // Pre-fill fields when an example, custom complex, or 3D reticle selection is targeted
  useEffect(() => {
    if (!structure) return;
    if (targetedSelection) {
      const isDna = dnaChains.some((c) => c.chain_id === targetedSelection.chain);
      setMutationType(isDna ? 'dna' : 'protein');
      setChain(targetedSelection.chain);
      setResseq(String(targetedSelection.resseq));
      const code = isDna
        ? (targetedSelection.resname.replace(/D/i, '') || 'A')
        : (AA3TO1[targetedSelection.resname.toUpperCase()] || targetedSelection.resname);
      setOrigCode(code);
      setNewCode(code === 'A' ? (isDna ? 'T' : 'G') : 'A');
      setError(null);
      setResult(null);
      return;
    }
    if (activeExample && structure.pdb_id === activeExample.WT_PDB) {
      setMutationType('protein');
      setChain(activeExample.chain || 'A');
      setResseq(String(activeExample.resseq || 567));
      setOrigCode(activeExample.orig || 'A');
      setNewCode(activeExample.mut || 'Y');
    } else {
      // Find first available chain with residues
      const targetChain = proteinChains[0] || chains[0];
      if (targetChain && targetChain.residues && targetChain.residues.length > 0) {
        const firstRes = targetChain.residues[0];
        setMutationType(targetChain.chain_type === 'dna' ? 'dna' : 'protein');
        setChain(targetChain.chain_id);
        setResseq(String(firstRes.resseq));
        setOrigCode(firstRes.one_letter);
        setNewCode(firstRes.one_letter === 'A' ? 'G' : 'A');
      }
      setError(null);
      setResult(null);
    }
  }, [activeExample, structure, targetedSelection]);

  function handleChainChange(newChainId: string) {
    setChain(newChainId);
    setError(null);
    setResult(null);
    const targetChain = chains.find((c) => c.chain_id === newChainId);
    if (targetChain && targetChain.residues && targetChain.residues.length > 0) {
      const currentRn = parseInt(resseq, 10);
      const existingRes = targetChain.residues.find((r) => r.resseq === currentRn);
      if (existingRes) {
        setOrigCode(existingRes.one_letter);
        if (newCode === existingRes.one_letter || !newCode) {
          setNewCode(existingRes.one_letter === 'A' ? (targetChain.chain_type === 'dna' ? 'T' : 'G') : 'A');
        }
      } else {
        const firstRes = targetChain.residues[0];
        setResseq(String(firstRes.resseq));
        setOrigCode(firstRes.one_letter);
        setNewCode(firstRes.one_letter === 'A' ? (targetChain.chain_type === 'dna' ? 'T' : 'G') : 'A');
      }
    }
  }

  function handleResseqChange(newResseqStr: string) {
    setResseq(newResseqStr);
    setError(null);
    const targetChain = chains.find((c) => c.chain_id === chain);
    if (targetChain && targetChain.residues) {
      const rn = parseInt(newResseqStr, 10);
      const res = targetChain.residues.find((r) => r.resseq === rn);
      if (res) {
        setOrigCode(res.one_letter);
        if (newCode === res.one_letter || !newCode) {
          setNewCode(res.one_letter === 'A' ? (targetChain.chain_type === 'dna' ? 'T' : 'G') : 'A');
        }
      }
    }
  }

  function handleTypeSwitch(type: 'protein' | 'dna') {
    setMutationType(type);
    setError(null);
    setResult(null);
    const list = type === 'protein'
      ? (proteinChains.length ? proteinChains : chains)
      : (dnaChains.length ? dnaChains : chains);
    if (list.length > 0) {
      const targetChain = list[0];
      setChain(targetChain.chain_id);
      if (targetChain.residues && targetChain.residues.length > 0) {
        const firstRes = targetChain.residues[0];
        setResseq(String(firstRes.resseq));
        setOrigCode(firstRes.one_letter);
        setNewCode(firstRes.one_letter === 'A' ? (type === 'dna' ? 'T' : 'G') : 'A');
      }
    }
  }

  async function handleSubmit() {
    if (!structure) {
      setError('Load a valid protein-DNA complex first.');
      return;
    }
    const rn = parseInt(resseq, 10);
    if (!chain || !resseq || isNaN(rn) || !origCode || !newCode) {
      setError('All mutation parameters are required.');
      return;
    }
    if (origCode.toUpperCase() === newCode.toUpperCase()) {
      setError(`Original and replacement ${mutationType === 'protein' ? 'amino acids' : 'nucleotides'} must differ.`);
      return;
    }

    setError(null);
    setIsLoading(true);
    setResult(null);

    try {
      const pred = await api.predict({
        pdb_id: structure.pdb_id,
        pdb_content: structure.pdb_id ? undefined : structure.pdb_text,
        mutation: {
          mutation_type: mutationType,
          chain,
          residue_number: rn,
          original_code: origCode.toUpperCase(),
          new_code: newCode.toUpperCase(),
          insertion_code: icode,
        },
      });

      setResult(pred);
      onMutationHighlight(chain, rn, true);
      onFocusResidue(chain, rn);
    } catch (e) {
      setError(extractErrorMessage(e));
    } finally {
      setIsLoading(false);
    }
  }

  function handleClear() {
    setResult(null);
    setError(null);
    if (chain && resseq) {
      onMutationHighlight(chain, parseInt(resseq, 10), false);
    }
  }

  const mutPreview =
    origCode && resseq && newCode
      ? `${chain}:${origCode}${resseq}${newCode}`
      : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* ── Mode Toggle ── */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: '1fr 1fr',
          background: 'var(--bg-pure)',
          border: '1px solid var(--border-dim)',
          borderRadius: 'var(--radius-xs)',
          padding: 2,
        }}
      >
        <button
          onClick={() => handleTypeSwitch('protein')}
          style={{
            background: mutationType === 'protein' ? 'var(--bg-surface)' : 'transparent',
            color: mutationType === 'protein' ? 'var(--accent-lime)' : 'var(--text-muted)',
            border: 'none',
            borderRadius: 'var(--radius-xs)',
            padding: '6px 8px',
            fontFamily: 'var(--font-mono)',
            fontSize: 10,
            fontWeight: 700,
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 5,
            transition: 'all 0.12s',
          }}
        >
          <Zap size={11} /> Protein Mutation
        </button>
        <button
          onClick={() => handleTypeSwitch('dna')}
          style={{
            background: mutationType === 'dna' ? 'var(--bg-surface)' : 'transparent',
            color: mutationType === 'dna' ? 'var(--accent-amber)' : 'var(--text-muted)',
            border: 'none',
            borderRadius: 'var(--radius-xs)',
            padding: '6px 8px',
            fontFamily: 'var(--font-mono)',
            fontSize: 10,
            fontWeight: 700,
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 5,
            transition: 'all 0.12s',
          }}
        >
          <Dna size={11} /> DNA Substitution
        </button>
      </div>

      {/* ── Mutation Descriptor Preview ── */}
      {mutPreview && (
        <div
          style={{
            background: 'var(--bg-panel-elevated)',
            border: `1px solid ${mutationType === 'protein' ? 'var(--border-lime)' : 'var(--border-amber)'}`,
            borderRadius: 'var(--radius-xs)',
            padding: '6px 10px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <span className="label-micro">Active Target</span>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: 14,
              fontWeight: 700,
              color: mutationType === 'protein' ? 'var(--accent-lime)' : 'var(--accent-amber)',
              letterSpacing: '0.08em',
            }}
          >
            {mutPreview}
          </span>
        </div>
      )}

      {/* ── Form Parameters ── */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
        <div>
          <label className="label-micro" style={{ display: 'block', marginBottom: 4 }}>
            {mutationType === 'protein' ? 'Protein Chain' : 'DNA Chain'}
          </label>
          <select
            className="select-technical"
            value={chain}
            onChange={(e) => handleChainChange(e.target.value)}
          >
            {(mutationType === 'protein'
              ? (proteinChains.length ? proteinChains : chains)
              : (dnaChains.length ? dnaChains : chains)
            ).map((c) => (
              <option key={c.chain_id} value={c.chain_id}>
                Chain {c.chain_id} ({c.chain_type.toUpperCase()})
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="label-micro" style={{ display: 'block', marginBottom: 4 }}>
            {mutationType === 'protein' ? 'Residue Index' : 'Nucleotide Index'}
          </label>
          <input
            className="input-technical"
            placeholder={mutationType === 'protein' ? 'e.g. 567' : 'e.g. 2'}
            value={resseq}
            onChange={(e) => handleResseqChange(e.target.value)}
            type="number"
            min={1}
          />
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
        <div>
          <label className="label-micro" style={{ display: 'block', marginBottom: 4 }}>
            {mutationType === 'protein' ? 'Wild-Type AA' : 'Wild-Type Base'}
          </label>
          {mutationType === 'protein' ? (
            <select
              className="select-technical"
              value={origCode}
              onChange={(e) => setOrigCode(e.target.value)}
            >
              <option value="">– Select –</option>
              {AA_LIST.map((aa) => (
                <option key={aa} value={aa}>
                  {aa} ({AA_NAMES[aa] || aa})
                </option>
              ))}
            </select>
          ) : (
            <select
              className="select-technical"
              value={origCode}
              onChange={(e) => setOrigCode(e.target.value)}
            >
              <option value="">– Select –</option>
              {DNA_BASES.map((b) => (
                <option key={b} value={b}>
                  {b} ({DNA_NAMES[b] || b})
                </option>
              ))}
            </select>
          )}
        </div>

        <div>
          <label className="label-micro" style={{ display: 'block', marginBottom: 4 }}>
            {mutationType === 'protein' ? 'Replacement AA' : 'Replacement Base'}
          </label>
          {mutationType === 'protein' ? (
            <select
              className="select-technical"
              value={newCode}
              onChange={(e) => setNewCode(e.target.value)}
            >
              <option value="">– Select –</option>
              {AA_LIST.map((aa) => (
                <option key={aa} value={aa}>
                  {aa} ({AA_NAMES[aa] || aa})
                </option>
              ))}
            </select>
          ) : (
            <select
              className="select-technical"
              value={newCode}
              onChange={(e) => setNewCode(e.target.value)}
            >
              <option value="">– Select –</option>
              {DNA_BASES.map((b) => (
                <option key={b} value={b}>
                  {b} ({DNA_NAMES[b] || b})
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {mutationType === 'protein' && (
        <div>
          <label className="label-micro" style={{ display: 'block', marginBottom: 4 }}>
            Insertion Code (Optional)
          </label>
          <input
            className="input-technical"
            placeholder="Blank unless insertion present (e.g. A, B)"
            maxLength={1}
            value={icode}
            onChange={(e) => setIcode(e.target.value.toUpperCase())}
          />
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
          <AlertCircle size={14} style={{ color: 'var(--accent-red)', flexShrink: 0, marginTop: 2 }} />
          <span style={{ fontSize: 11, color: 'var(--accent-red)', fontFamily: 'var(--font-mono)' }}>{error}</span>
        </div>
      )}

      {/* ── Primary Action CTA ── */}
      <div style={{ display: 'flex', gap: 6 }}>
        <button
          className="btn btn-lime"
          disabled={isLoading || !structure}
          onClick={handleSubmit}
          style={{ flex: 1, padding: '9px 12px', fontSize: 11 }}
        >
          {isLoading ? (
            <>
              <span className="spinner-lime" style={{ borderTopColor: '#000' }} />
              RUNNING PERTURBATION PIPELINE…
            </>
          ) : (
            <>
              <Zap size={13} /> ANALYZE PERTURBATION
            </>
          )}
        </button>
        {result && (
          <button className="btn btn-outline" onClick={handleClear} style={{ fontSize: 10 }}>
            RESET
          </button>
        )}
      </div>

      {!structure && (
        <div
          style={{
            background: 'var(--bg-pure)',
            border: '1px solid var(--border-dim)',
            borderRadius: 'var(--radius-xs)',
            padding: '10px',
            fontSize: 11,
            color: 'var(--text-muted)',
            fontFamily: 'var(--font-mono)',
          }}
        >
          Load a complex from the Structure panel to calibrate spatial coordinates.
        </div>
      )}

      {/* ── Results Dashboard ── */}
      {result && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 6 }}>
          {/* Status Badge */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              background: 'var(--bg-panel-elevated)',
              border: '1px solid var(--border-dim)',
              padding: '6px 10px',
              borderRadius: 'var(--radius-xs)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle2 size={13} style={{ color: 'var(--accent-lime)' }} />
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 700, color: 'var(--text-primary)' }}>
                COORDINATES VALIDATED
              </span>
            </div>
            <span className="badge-tech badge-lime">PIPELINE VERIFIED</span>
          </div>

          {/* Quick Hero Stat Trio */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 6 }}>
            {result.mutation.mutation_type === 'dna' ? (
              <>
                <div style={{ background: 'var(--bg-panel-elevated)', border: '1px solid var(--border-amber)', borderRadius: 'var(--radius-xs)', padding: '8px', textAlign: 'center' }}>
                  <div className="label-micro" style={{ marginBottom: 2 }}>Base Shift</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, color: 'var(--accent-amber)' }}>
                    {result.mutation.original_code} → {result.mutation.new_code}
                  </div>
                  <div style={{ fontSize: 8, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>DNA Base Sub</div>
                </div>

                <div style={{ background: 'var(--bg-panel-elevated)', border: '1px solid var(--border-default)', borderRadius: 'var(--radius-xs)', padding: '8px', textAlign: 'center' }}>
                  <div className="label-micro" style={{ marginBottom: 2 }}>Dist to Protein</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, color: 'var(--accent-lime)' }}>
                    {result.interface_context?.min_dna_dist != null ? `${result.interface_context.min_dna_dist.toFixed(1)}Å` : 'N/A'}
                  </div>
                  <div style={{ fontSize: 8, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>Interface Gap</div>
                </div>

                <div style={{ background: 'var(--bg-panel-elevated)', border: '1px solid var(--border-default)', borderRadius: 'var(--radius-xs)', padding: '8px', textAlign: 'center' }}>
                  <div className="label-micro" style={{ marginBottom: 2 }}>8Å Pocket</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, color: 'var(--accent-lime)' }}>
                    {result.interface_context?.n_nearby_atoms ?? 0}
                  </div>
                  <div style={{ fontSize: 8, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>Heavy Atoms</div>
                </div>
              </>
            ) : (
              <>
                <div style={{ background: 'var(--bg-panel-elevated)', border: '1px solid var(--border-default)', borderRadius: 'var(--radius-xs)', padding: '8px', textAlign: 'center' }}>
                  <div className="label-micro" style={{ marginBottom: 2 }}>ΔContacts</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, color: ((result.phase3_predictions?.delta_contacts?.value ?? result.empirical_data?.targets.delta_contacts ?? 0) < 0) ? 'var(--accent-red)' : 'var(--accent-lime)' }}>
                    {result.phase3_predictions?.delta_contacts?.value != null
                      ? `${result.phase3_predictions.delta_contacts.value > 0 ? '+' : ''}${result.phase3_predictions.delta_contacts.value.toFixed(2)}`
                      : (result.empirical_data?.targets.delta_contacts != null
                          ? `${result.empirical_data.targets.delta_contacts > 0 ? '+' : ''}${result.empirical_data.targets.delta_contacts}`
                          : (result.model_predictions.H5_tabular?.delta_contacts != null ? `${result.model_predictions.H5_tabular.delta_contacts > 0 ? '+' : ''}${result.model_predictions.H5_tabular.delta_contacts}` : 'N/A'))}
                  </div>
                  <div style={{ fontSize: 8, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>Phase 3 Net Derived</div>
                </div>

                <div style={{ background: 'var(--bg-panel-elevated)', border: '1px solid var(--border-default)', borderRadius: 'var(--radius-xs)', padding: '8px', textAlign: 'center' }}>
                  <div className="label-micro" style={{ marginBottom: 2 }}>ΔHBonds</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, color: ((result.phase3_predictions?.delta_hbonds?.value ?? result.empirical_data?.targets.delta_hbonds ?? 0) < 0) ? 'var(--accent-red)' : 'var(--accent-amber)' }}>
                    {result.phase3_predictions?.delta_hbonds?.value != null
                      ? `${result.phase3_predictions.delta_hbonds.value > 0 ? '+' : ''}${result.phase3_predictions.delta_hbonds.value.toFixed(2)}`
                      : (result.empirical_data?.targets.delta_hbonds != null
                          ? `${result.empirical_data.targets.delta_hbonds > 0 ? '+' : ''}${result.empirical_data.targets.delta_hbonds}`
                          : 'N/A')}
                  </div>
                  <div style={{ fontSize: 8, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>Phase 3 Blended</div>
                </div>

                <div style={{ background: 'var(--bg-panel-elevated)', border: '1px solid var(--border-default)', borderRadius: 'var(--radius-xs)', padding: '8px', textAlign: 'center' }}>
                  <div className="label-micro" style={{ marginBottom: 2 }}>8Å Strain</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, color: 'var(--accent-lime)' }}>
                    {result.phase3_predictions?.internal_deformation_8A?.value != null
                      ? `${result.phase3_predictions.internal_deformation_8A.value.toFixed(2)}Å`
                      : (result.empirical_data?.targets.internal_deformation_8A != null
                          ? `${result.empirical_data.targets.internal_deformation_8A.toFixed(2)}Å`
                          : (result.model_predictions.H5_tabular?.internal_deformation_8A != null ? `${result.model_predictions.H5_tabular.internal_deformation_8A.toFixed(2)}Å` : 'N/A'))}
                  </div>
                  <div style={{ fontSize: 8, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>Model R3 Router</div>
                </div>
              </>
            )}
          </div>

          {/* Quick Reticle Focus CTA */}
          <button
            className="btn btn-ghost"
            style={{ fontSize: 10, padding: '5px 8px', width: '100%' }}
            onClick={() => {
              onMutationHighlight(result.mutation.chain, result.mutation.residue_number, true);
              onFocusResidue(result.mutation.chain, result.mutation.residue_number);
            }}
          >
            <Sparkles size={11} style={{ color: 'var(--accent-lime)' }} /> FOCUS 3D RETICLE ON MUTATION SITE
          </button>

          {result.warnings.map((w, idx) => (
            <div
              key={idx}
              style={{
                background: 'var(--accent-amber-dim)',
                border: '1px solid var(--border-amber)',
                borderRadius: 'var(--radius-xs)',
                padding: '7px 9px',
                fontSize: 10,
                color: 'var(--accent-amber)',
                fontFamily: 'var(--font-mono)',
                display: 'flex',
                gap: 5,
              }}
            >
              <AlertCircle size={12} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>{w}</span>
            </div>
          ))}

          {/* ── 1. Phase 3 Machine Learning Predictions ── */}
          {result.phase3_predictions && Object.keys(result.phase3_predictions).length > 0 && (
            <div
              style={{
                background: 'var(--bg-panel)',
                border: '1px solid var(--border-default)',
                borderRadius: 'var(--radius-xs)',
                padding: '10px 12px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <Zap size={12} style={{ color: 'var(--accent-lime)' }} />
                  <span className="label-micro" style={{ color: 'var(--accent-lime)' }}>
                    Phase 3 Machine Learning Predictions
                  </span>
                </div>
                <span className="badge-tech badge-lime">5-FOLD GROUPED CV</span>
              </div>

              {/* Interfacial Contacts & Hydrogen Bonds */}
              <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: 4, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Interface Contacts & H-Bonds
              </div>
              <ScientificMetricRow
                label="Net ΔContacts"
                value={result.phase3_predictions.delta_contacts?.value}
                uncertainty={result.phase3_predictions.delta_contacts?.uncertainty}
                unit={result.phase3_predictions.delta_contacts?.unit}
                modelName={result.phase3_predictions.delta_contacts?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="Contacts Lost"
                value={result.phase3_predictions.contacts_lost?.value}
                uncertainty={result.phase3_predictions.contacts_lost?.uncertainty}
                unit={result.phase3_predictions.contacts_lost?.unit}
                modelName={result.phase3_predictions.contacts_lost?.model}
                provenance="phase3"
                deltaDir="negative"
              />
              <ScientificMetricRow
                label="Contacts Gained"
                value={result.phase3_predictions.contacts_gained?.value}
                uncertainty={result.phase3_predictions.contacts_gained?.uncertainty}
                unit={result.phase3_predictions.contacts_gained?.unit}
                modelName={result.phase3_predictions.contacts_gained?.model}
                provenance="phase3"
                deltaDir="positive"
              />
              <ScientificMetricRow
                label="Net ΔHBonds"
                value={result.phase3_predictions.delta_hbonds?.value}
                uncertainty={result.phase3_predictions.delta_hbonds?.uncertainty}
                unit={result.phase3_predictions.delta_hbonds?.unit}
                modelName={result.phase3_predictions.delta_hbonds?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="HBonds Lost"
                value={result.phase3_predictions.hbonds_lost?.value}
                uncertainty={result.phase3_predictions.hbonds_lost?.uncertainty}
                unit={result.phase3_predictions.hbonds_lost?.unit}
                modelName={result.phase3_predictions.hbonds_lost?.model}
                provenance="phase3"
                deltaDir="negative"
              />
              <ScientificMetricRow
                label="HBonds Gained"
                value={result.phase3_predictions.hbonds_gained?.value}
                uncertainty={result.phase3_predictions.hbonds_gained?.uncertainty}
                unit={result.phase3_predictions.hbonds_gained?.unit}
                modelName={result.phase3_predictions.hbonds_gained?.model}
                provenance="phase3"
                deltaDir="positive"
              />

              {/* Conformational & Surface Perturbations */}
              <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 8, marginBottom: 4, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Conformational & Surface Perturbations
              </div>
              <ScientificMetricRow
                label="ΔBSA (Buried Area)"
                value={result.phase3_predictions.delta_bsa?.value}
                uncertainty={result.phase3_predictions.delta_bsa?.uncertainty}
                unit={result.phase3_predictions.delta_bsa?.unit}
                modelName={result.phase3_predictions.delta_bsa?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="Interface RMSD"
                value={result.phase3_predictions.interface_rmsd?.value}
                uncertainty={result.phase3_predictions.interface_rmsd?.uncertainty}
                unit={result.phase3_predictions.interface_rmsd?.unit}
                modelName={result.phase3_predictions.interface_rmsd?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="Global Backbone RMSD"
                value={result.phase3_predictions.global_bb_rmsd?.value}
                uncertainty={result.phase3_predictions.global_bb_rmsd?.uncertainty}
                unit={result.phase3_predictions.global_bb_rmsd?.unit}
                modelName={result.phase3_predictions.global_bb_rmsd?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="8Å Internal Deformation"
                value={result.phase3_predictions.internal_deformation_8A?.value}
                uncertainty={result.phase3_predictions.internal_deformation_8A?.uncertainty}
                unit={result.phase3_predictions.internal_deformation_8A?.unit}
                modelName={result.phase3_predictions.internal_deformation_8A?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="Aligned Cα Displacement"
                value={result.phase3_predictions.ca_displacement?.value}
                uncertainty={result.phase3_predictions.ca_displacement?.uncertainty}
                unit={result.phase3_predictions.ca_displacement?.unit}
                modelName={result.phase3_predictions.ca_displacement?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="Mutation-Site ΔSASA"
                value={result.phase3_predictions.delta_mut_res_sasa?.value}
                uncertainty={result.phase3_predictions.delta_mut_res_sasa?.uncertainty}
                unit={result.phase3_predictions.delta_mut_res_sasa?.unit}
                modelName={result.phase3_predictions.delta_mut_res_sasa?.model}
                provenance="phase3"
              />

              {/* Remodeling Probabilities & Grooves */}
              <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 8, marginBottom: 4, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Remodeling Probabilities & Grooves
              </div>
              {result.phase3_predictions.prob_contact_loss?.value != null && (
                <ScientificMetricRow
                  label="P(Contact Loss)"
                  value={result.phase3_predictions.prob_contact_loss.value}
                  modelName={result.phase3_predictions.prob_contact_loss.model}
                  provenance="phase3"
                  deltaDir="negative"
                />
              )}
              {result.phase3_predictions.prob_contact_gain?.value != null && (
                <ScientificMetricRow
                  label="P(Contact Gain)"
                  value={result.phase3_predictions.prob_contact_gain.value}
                  modelName={result.phase3_predictions.prob_contact_gain.model}
                  provenance="phase3"
                  deltaDir="positive"
                />
              )}
              <ScientificMetricRow
                label="ΔMajor Groove Width"
                value={result.phase3_predictions.delta_major_groove_width?.value}
                unit={result.phase3_predictions.delta_major_groove_width?.unit}
                modelName={result.phase3_predictions.delta_major_groove_width?.model}
                provenance="phase3"
              />
              <ScientificMetricRow
                label="ΔMinor Groove Width"
                value={result.phase3_predictions.delta_minor_groove_width?.value}
                unit={result.phase3_predictions.delta_minor_groove_width?.unit}
                modelName={result.phase3_predictions.delta_minor_groove_width?.model}
                provenance="phase3"
              />
            </div>
          )}

          {/* ── 2. Canonical Empirical Ground Truth (v3 Repaired) ── */}
          {result.empirical_data && (
            <div
              style={{
                background: 'var(--bg-panel)',
                border: '1px solid var(--border-default)',
                borderRadius: 'var(--radius-xs)',
                padding: '10px 12px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <Database size={12} style={{ color: 'var(--accent-amber)' }} />
                  <span className="label-micro" style={{ color: 'var(--accent-amber)' }}>
                    Canonical Experimental Ground Truth (v3 Repaired)
                  </span>
                </div>
                <span className="badge-tech badge-gold">{result.empirical_data.quality_tier} TIER</span>
              </div>

              <ScientificMetricRow
                label="Net ΔContacts"
                value={result.empirical_data.targets.delta_contacts}
                unit="cnt"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="Contacts Lost"
                value={result.empirical_data.targets.contacts_lost}
                unit="cnt"
                provenance="experimental"
                deltaDir="negative"
              />
              <ScientificMetricRow
                label="Contacts Gained"
                value={result.empirical_data.targets.contacts_gained}
                unit="cnt"
                provenance="experimental"
                deltaDir="positive"
              />
              <ScientificMetricRow
                label="Net ΔHBonds"
                value={result.empirical_data.targets.delta_hbonds}
                unit="hb"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="HBonds Lost"
                value={result.empirical_data.targets.hbonds_lost}
                unit="hb"
                provenance="experimental"
                deltaDir="negative"
              />
              <ScientificMetricRow
                label="HBonds Gained"
                value={result.empirical_data.targets.hbonds_gained}
                unit="hb"
                provenance="experimental"
                deltaDir="positive"
              />
              <ScientificMetricRow
                label="8Å Internal Deformation"
                value={result.empirical_data.targets.internal_deformation_8A}
                unit="Å"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="Cα Displacement (aligned)"
                value={result.empirical_data.targets.ca_displacement}
                unit="Å"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="Local Interface RMSD"
                value={result.empirical_data.targets.local_rmsd}
                unit="Å"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="Global Backbone RMSD"
                value={result.empirical_data.targets.global_bb_rmsd}
                unit="Å"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="ΔBSA (Buried Area)"
                value={result.empirical_data.targets.delta_bsa}
                unit="Å²"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="ΔSASA Complex"
                value={result.empirical_data.targets.delta_sasa_complex}
                unit="Å²"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="ΔMin DNA Distance"
                value={result.empirical_data.targets.delta_min_dna_dist}
                unit="Å"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="ΔMajor Groove Width"
                value={result.empirical_data.targets.delta_major_groove_width}
                unit="Å"
                provenance="experimental"
              />
              <ScientificMetricRow
                label="ΔMinor Groove Width"
                value={result.empirical_data.targets.delta_minor_groove_width}
                unit="Å"
                provenance="experimental"
              />
            </div>
          )}

          {/* 2. Specialist Models & Calibrated Uncertainty */}
          {result.empirical_data?.specialist_predictions && (
            <div
              style={{
                background: 'var(--bg-panel)',
                border: '1px solid var(--border-default)',
                borderRadius: 'var(--radius-xs)',
                padding: '10px 12px',
              }}
            >
              <button
                onClick={() => setShowSpecialists(!showSpecialists)}
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--text-secondary)',
                  cursor: 'pointer',
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: 0,
                  marginBottom: showSpecialists ? 8 : 0,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  <Sparkles size={11} style={{ color: 'var(--accent-lime)' }} />
                  <span className="label-micro" style={{ color: 'var(--accent-lime)' }}>
                    Specialist Ensemble & Calibrated σ
                  </span>
                </div>
                {showSpecialists ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
              </button>

              {showSpecialists && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                  {Object.entries(result.empirical_data.specialist_predictions).map(([name, spec]) => (
                    <div
                      key={name}
                      style={{
                        background: 'var(--bg-pure)',
                        border: '1px solid var(--border-hairline)',
                        borderRadius: 'var(--radius-xs)',
                        padding: '6px 8px',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10 }}>
                        <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--text-primary)' }}>
                          {name.replace('Model_', '').replace(/_/g, ' ')}
                        </span>
                        <span style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                          {spec.architecture.split('(')[0]}
                        </span>
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 3, alignItems: 'baseline' }}>
                        <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>Predicted deformation</span>
                        <div style={{ display: 'flex', gap: 4, alignItems: 'baseline' }}>
                          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, fontWeight: 700, color: 'var(--accent-lime)' }}>
                            {spec.pred_internal_deform != null ? `${spec.pred_internal_deform.toFixed(3)} Å` : 'N/A'}
                          </span>
                          {spec.sigma_calibrated != null && (
                            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--accent-amber)' }}>
                              ±{spec.sigma_calibrated.toFixed(3)}
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 3. Live H5 Regressor & Remodeling Classifier */}
          {result.model_predictions.H5_tabular && (
            <div
              style={{
                background: 'var(--bg-panel)',
                border: '1px solid var(--border-default)',
                borderRadius: 'var(--radius-xs)',
                padding: '10px 12px',
              }}
            >
              <div className="label-micro" style={{ marginBottom: 6 }}>
                Live Model Inference (H5 GBDT Regressor & Classifier)
              </div>
              <ScientificMetricRow
                label="8Å Internal Deformation"
                value={result.model_predictions.H5_tabular.internal_deformation_8A}
                unit="Å"
                provenance="model"
                uncertainty={result.model_predictions.H5_tabular.sigma_calibrated}
              />
              <ScientificMetricRow
                label="Predicted ΔContacts"
                value={result.model_predictions.H5_tabular.delta_contacts}
                unit="cnt"
                provenance="model"
              />
              {result.model_predictions.H5_tabular.has_remodeling_prob != null && (
                <ScientificMetricRow
                  label="P(Contact Remodeling)"
                  value={result.model_predictions.H5_tabular.has_remodeling_prob}
                  provenance="model"
                />
              )}
            </div>
          )}

          {/* 4. Interface Geometry Context */}
          {result.interface_context && (
            <div
              style={{
                background: 'var(--bg-panel)',
                border: '1px solid var(--border-dim)',
                borderRadius: 'var(--radius-xs)',
                padding: '8px 10px',
              }}
            >
              <button
                onClick={() => setShowContext(!showContext)}
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--text-secondary)',
                  cursor: 'pointer',
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: 0,
                }}
              >
                <span className="label-micro">3D Spatial Interface Context</span>
                {showContext ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
              </button>

              {showContext && (
                <div style={{ marginTop: 6, display: 'flex', flexDirection: 'column', gap: 2 }}>
                  <ScientificMetricRow
                    label="Atoms within 8Å Sphere"
                    value={result.interface_context.n_nearby_atoms}
                    provenance="model"
                  />
                  <ScientificMetricRow
                    label="Nearby Protein Atoms"
                    value={result.interface_context.n_protein_atoms}
                    provenance="model"
                  />
                  <ScientificMetricRow
                    label="Nearby DNA Atoms"
                    value={result.interface_context.n_dna_atoms}
                    provenance="model"
                  />
                  <ScientificMetricRow
                    label="Distance to DNA"
                    value={result.interface_context.min_dna_dist}
                    unit="Å"
                    provenance="model"
                  />
                  <div className="data-row">
                    <span className="data-label">Interface Classification</span>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: 11,
                        fontWeight: 700,
                        color: result.interface_context.at_interface ? 'var(--accent-lime)' : 'var(--text-muted)',
                      }}
                    >
                      {result.interface_context.at_interface ? 'INTERFACE RESIDUE (<8Å)' : 'CORE / BURIED'}
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 5. Chemical Deltas */}
          {result.mutation_chemistry && (
            <div
              style={{
                background: 'var(--bg-panel)',
                border: '1px solid var(--border-dim)',
                borderRadius: 'var(--radius-xs)',
                padding: '8px 10px',
              }}
            >
              <button
                onClick={() => setShowChemistry(!showChemistry)}
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--text-secondary)',
                  cursor: 'pointer',
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: 0,
                }}
              >
                <span className="label-micro">Sidechain Chemical Property Shifts</span>
                {showChemistry ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
              </button>

              {showChemistry && (
                <div style={{ marginTop: 6 }}>
                  {Object.entries(result.mutation_chemistry).map(([k, v]) => (
                    <ScientificMetricRow
                      key={k}
                      label={k.replace('delta_', 'Δ ')}
                      value={v as number}
                      provenance="model"
                    />
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 6. DNA Base Substitution Properties */}
          {result.dna_properties && (
            <div
              style={{
                background: 'var(--bg-panel)',
                border: '1px solid var(--border-amber)',
                borderRadius: 'var(--radius-xs)',
                padding: '8px 10px',
              }}
            >
              <div className="label-micro" style={{ color: 'var(--accent-amber)', marginBottom: 6 }}>
                Nucleotide Base Substitution Properties
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: 6 }}>
                <div style={{ background: 'var(--bg-pure)', padding: '6px 8px', borderRadius: 'var(--radius-xs)', border: '1px solid var(--border-dim)' }}>
                  <div className="label-micro">Wild-Type Base ({result.mutation.original_code})</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 700, color: 'var(--text-primary)', marginTop: 2 }}>
                    {result.dna_properties.wt_base.type} · {result.dna_properties.wt_base.mw} Da
                  </div>
                  <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>
                    Pairs with {result.dna_properties.wt_base.base_pair} · {result.dna_properties.wt_base.h_donors}D / {result.dna_properties.wt_base.h_acceptors}A
                  </div>
                </div>
                <div style={{ background: 'var(--bg-pure)', padding: '6px 8px', borderRadius: 'var(--radius-xs)', border: '1px solid var(--border-amber)' }}>
                  <div className="label-micro" style={{ color: 'var(--accent-amber)' }}>Mutant Base ({result.mutation.new_code})</div>
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 700, color: 'var(--accent-amber)', marginTop: 2 }}>
                    {result.dna_properties.mut_base.type} · {result.dna_properties.mut_base.mw} Da
                  </div>
                  <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>
                    Pairs with {result.dna_properties.mut_base.base_pair} · {result.dna_properties.mut_base.h_donors}D / {result.dna_properties.mut_base.h_acceptors}A
                  </div>
                </div>
              </div>
              {result.dna_properties.note && (
                <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', lineHeight: 1.4 }}>
                  {result.dna_properties.note}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

const AA_NAMES: Record<string, string> = {
  A: 'Ala', R: 'Arg', N: 'Asn', D: 'Asp', C: 'Cys',
  Q: 'Gln', E: 'Glu', G: 'Gly', H: 'His', I: 'Ile',
  L: 'Leu', K: 'Lys', M: 'Met', F: 'Phe', P: 'Pro',
  S: 'Ser', T: 'Thr', W: 'Trp', Y: 'Tyr', V: 'Val',
};

const DNA_NAMES: Record<string, string> = {
  A: 'Adenine', T: 'Thymine', C: 'Cytosine', G: 'Guanine',
};
