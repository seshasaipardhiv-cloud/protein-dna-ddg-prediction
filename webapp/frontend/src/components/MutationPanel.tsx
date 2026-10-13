/**
 * MutationPanel.tsx — Dual-Mode Mutation Workflow & Structural Target Visualizer
 *
 * Supports:
 *  - Protein mutations: Chain, Residue #, WT AA, Replacement AA, Insertion code
 *  - DNA substitutions: DNA Chain, Position, WT Base, Replacement Base
 *  - Strict client + server validation against real atomic coordinates
 *  - Comprehensive target metric display across all 9 canonical categories
 *  - Specialist model predictions (Model V0, Model G4, Model H5) with calibrated uncertainty σ
 *  - Live H5 HistGradientBoosting inference for novel complexes
 *  - Chemical deltas and interface geometric context
 */

import { useState, useEffect } from 'react';
import {
  Zap,
  Dna,
  ChevronDown,
  ChevronRight,
  AlertCircle,
  CheckCircle,
  Info,
  Layers,
  Sparkles,
} from 'lucide-react';
import { api, extractErrorMessage } from '../api/client';
import type { StructureLoadResult, PredictionResult, ExamplePair } from '../types/api';

const AA_LIST = 'ACDEFGHIKLMNPQRSTVWY'.split('');
const DNA_BASES = ['A', 'T', 'C', 'G'];

interface Props {
  structure: StructureLoadResult | null;
  activeExample?: ExamplePair | null;
  onMutationHighlight: (chain: string, resseq: number, show: boolean) => void;
  onFocusResidue: (chain: string, resseq: number) => void;
}

function MetricRow({
  label,
  value,
  unit,
  source,
  uncertainty,
  positive,
}: {
  label: string;
  value: number | null | undefined;
  unit?: string;
  source: 'experimental' | 'model' | 'specialist';
  uncertainty?: number | null;
  positive?: boolean;
}) {
  if (value == null) return null;

  const color =
    positive === undefined
      ? 'var(--text-primary)'
      : (value > 0) === positive
      ? 'var(--accent-green)'
      : 'var(--accent-red)';

  const badgeClass =
    source === 'experimental'
      ? 'badge-experimental'
      : source === 'specialist'
      ? 'badge-model'
      : 'badge-silver';

  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 6,
        padding: '5px 0',
        borderBottom: '1px solid var(--border-dim)',
      }}
    >
      <span style={{ fontSize: 11, color: 'var(--text-muted)', flex: 1 }}>{label}</span>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 4 }}>
        <span style={{ fontSize: 12, fontFamily: 'monospace', fontWeight: 600, color }}>
          {value > 0 ? '+' : ''}
          {typeof value === 'number' ? value.toFixed(3) : value}
          {unit && <span style={{ fontSize: 10, color: 'var(--text-muted)', marginLeft: 3 }}>{unit}</span>}
        </span>
        {uncertainty != null && (
          <span style={{ fontSize: 10, fontFamily: 'monospace', color: 'var(--accent-yellow)' }} title="Calibrated standard error (1σ)">
            ±{uncertainty.toFixed(3)}
          </span>
        )}
      </div>
      <span className={`badge ${badgeClass}`} style={{ fontSize: 9, padding: '1px 5px' }}>
        {source === 'experimental' ? 'EXP' : source === 'specialist' ? 'SPEC' : 'MDL'}
      </span>
    </div>
  );
}

export default function MutationPanel({
  structure,
  activeExample,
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

  const [showChem, setShowChem] = useState(false);
  const [showContext, setShowContext] = useState(false);
  const [showSpecialists, setShowSpecialists] = useState(true);

  const chains = structure?.summary.chains ?? [];
  const proteinChains = chains.filter((c) => c.chain_type === 'protein');
  const dnaChains = chains.filter((c) => c.chain_type === 'dna');

  // Pre-fill fields if an example complex is active
  useEffect(() => {
    if (activeExample && structure && structure.pdb_id === activeExample.WT_PDB) {
      setMutationType('protein');
      setChain(activeExample.chain || 'A');
      setResseq(String(activeExample.resseq || 567));
      setOrigCode(activeExample.orig || 'A');
      setNewCode(activeExample.mut || 'Y');
    }
  }, [activeExample, structure]);

  // Adjust default chain when switching between protein and DNA
  function handleTypeSwitch(type: 'protein' | 'dna') {
    setMutationType(type);
    setError(null);
    setResult(null);
    if (type === 'protein') {
      if (proteinChains.length > 0) setChain(proteinChains[0].chain_id);
      setOrigCode('');
      setNewCode('');
    } else {
      if (dnaChains.length > 0) setChain(dnaChains[0].chain_id);
      else if (chains.length > 0) setChain(chains[0].chain_id);
      setOrigCode('A');
      setNewCode('T');
    }
  }

  async function handleSubmit() {
    if (!structure) {
      setError('Load a structure first');
      return;
    }
    const rn = parseInt(resseq, 10);
    if (!chain || !resseq || isNaN(rn) || !origCode || !newCode) {
      setError('All fields are required');
      return;
    }
    if (origCode.toUpperCase() === newCode.toUpperCase()) {
      setError(`Original and replacement ${mutationType === 'protein' ? 'amino acids' : 'bases'} must differ`);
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
    <div>
      {/* Dual-Mode Selector */}
      <div style={{ display: 'flex', gap: 4, marginBottom: 12 }}>
        <button
          className={`btn ${mutationType === 'protein' ? 'btn-primary' : 'btn-ghost'}`}
          style={{ flex: 1, justifyContent: 'center', fontSize: 11 }}
          onClick={() => handleTypeSwitch('protein')}
        >
          <Zap size={12} /> Protein Mutation
        </button>
        <button
          className={`btn ${mutationType === 'dna' ? 'btn-primary' : 'btn-ghost'}`}
          style={{ flex: 1, justifyContent: 'center', fontSize: 11 }}
          onClick={() => handleTypeSwitch('dna')}
        >
          <Dna size={12} /> DNA Substitution
        </button>
      </div>

      {/* Mutation string preview badge */}
      {mutPreview && (
        <div
          style={{
            textAlign: 'center',
            fontFamily: 'monospace',
            fontSize: 18,
            fontWeight: 700,
            color: mutationType === 'protein' ? 'var(--accent-magenta)' : 'var(--accent-orange)',
            marginBottom: 10,
            letterSpacing: 1.5,
          }}
        >
          {mutPreview}
        </div>
      )}

      {/* Inputs */}
      <div className="form-row">
        <div className="form-field">
          <label className="form-label">{mutationType === 'protein' ? 'Protein Chain' : 'DNA Chain'}</label>
          <select className="select" value={chain} onChange={(e) => setChain(e.target.value)}>
            {(mutationType === 'protein' ? (proteinChains.length ? proteinChains : chains) : (dnaChains.length ? dnaChains : chains)).map((c) => (
              <option key={c.chain_id} value={c.chain_id}>
                {c.chain_id} ({c.chain_type})
              </option>
            ))}
          </select>
        </div>

        <div className="form-field">
          <label className="form-label">{mutationType === 'protein' ? 'Residue #' : 'Position #'}</label>
          <input
            className="input mono"
            placeholder={mutationType === 'protein' ? 'e.g. 567' : 'e.g. 12'}
            value={resseq}
            onChange={(e) => setResseq(e.target.value)}
            type="number"
            min={1}
          />
        </div>
      </div>

      <div className="form-row">
        <div className="form-field">
          <label className="form-label">{mutationType === 'protein' ? 'WT Amino Acid' : 'WT Base'}</label>
          {mutationType === 'protein' ? (
            <select className="select" value={origCode} onChange={(e) => setOrigCode(e.target.value)}>
              <option value="">– Select –</option>
              {AA_LIST.map((aa) => (
                <option key={aa} value={aa}>
                  {aa} ({AA1TO3_MAP[aa] || aa})
                </option>
              ))}
            </select>
          ) : (
            <select className="select" value={origCode} onChange={(e) => setOrigCode(e.target.value)}>
              <option value="">– Select –</option>
              {DNA_BASES.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="form-field">
          <label className="form-label">{mutationType === 'protein' ? 'Mutant AA' : 'New Base'}</label>
          {mutationType === 'protein' ? (
            <select className="select" value={newCode} onChange={(e) => setNewCode(e.target.value)}>
              <option value="">– Select –</option>
              {AA_LIST.map((aa) => (
                <option key={aa} value={aa}>
                  {aa} ({AA1TO3_MAP[aa] || aa})
                </option>
              ))}
            </select>
          ) : (
            <select className="select" value={newCode} onChange={(e) => setNewCode(e.target.value)}>
              <option value="">– Select –</option>
              {DNA_BASES.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {mutationType === 'protein' && (
        <div className="form-field">
          <label className="form-label">Insertion Code (optional)</label>
          <input
            className="input mono"
            placeholder="leave blank if none"
            maxLength={1}
            value={icode}
            onChange={(e) => setIcode(e.target.value.toUpperCase())}
          />
        </div>
      )}

      {error && (
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 6, marginBottom: 8 }}>
          <AlertCircle size={14} style={{ color: 'var(--accent-red)', flexShrink: 0, marginTop: 2 }} />
          <span style={{ fontSize: 12, color: 'var(--accent-red)' }}>{error}</span>
        </div>
      )}

      <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
        <button
          className="btn btn-primary"
          disabled={isLoading || !structure}
          onClick={handleSubmit}
          style={{ flex: 1, justifyContent: 'center' }}
        >
          {isLoading ? (
            <>
              <span className="spinner" /> Analyzing…
            </>
          ) : (
            <>
              <Zap size={13} /> Predict & Validate
            </>
          )}
        </button>
        {result && (
          <button className="btn btn-ghost" onClick={handleClear}>
            Clear
          </button>
        )}
      </div>

      {!structure && (
        <div className="info-box" style={{ marginTop: 10 }}>
          Load a structure first from the Structure panel.
        </div>
      )}

      {/* ── Results Display ──────────────────────────────────────────────── */}
      {result && (
        <div style={{ marginTop: 14 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8 }}>
            <CheckCircle size={14} style={{ color: 'var(--accent-green)' }} />
            <span style={{ fontSize: 12, color: 'var(--accent-green)', fontWeight: 600 }}>
              {mutationType === 'protein' ? 'Residue' : 'Nucleotide'} validated against 3D coordinates
            </span>
          </div>

          {result.warnings.map((w, i) => (
            <div key={i} className="warn-box" style={{ marginBottom: 8, fontSize: 11 }}>
              <AlertCircle size={12} style={{ display: 'inline', marginRight: 4 }} />
              {w}
            </div>
          ))}

          {/* 1. Empirical Ground Truth (if complex in N=303 dataset) */}
          {result.empirical_data && (
            <div style={{ marginBottom: 12 }}>
              <div className="section-title" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span>Canonical Empirical Targets</span>
                <span className={`badge badge-${result.empirical_data.quality_tier.toLowerCase()}`}>
                  {result.empirical_data.quality_tier}
                </span>
                <span style={{ fontSize: 10, color: 'var(--text-muted)', marginLeft: 'auto' }}>
                  {result.empirical_data.protein_family}
                </span>
              </div>

              {/* Grouped Target Rows */}
              <MetricRow label="Net ΔContacts" value={result.empirical_data.targets.delta_contacts} unit="contacts" source="experimental" />
              <MetricRow label="Contacts lost" value={result.empirical_data.targets.contacts_lost} unit="contacts" source="experimental" positive={false} />
              <MetricRow label="Contacts gained" value={result.empirical_data.targets.contacts_gained} unit="contacts" source="experimental" positive={true} />
              <MetricRow label="Net ΔHBonds" value={result.empirical_data.targets.delta_hbonds} unit="H-bonds" source="experimental" />
              <MetricRow label="HBonds lost" value={result.empirical_data.targets.hbonds_lost} unit="H-bonds" source="experimental" positive={false} />
              <MetricRow label="HBonds gained" value={result.empirical_data.targets.hbonds_gained} unit="H-bonds" source="experimental" positive={true} />
              <MetricRow label="8Å Internal Deformation" value={result.empirical_data.targets.internal_deformation_8A} unit="Å" source="experimental" positive={false} />
              <MetricRow label="Cα displacement (aligned)" value={result.empirical_data.targets.ca_displacement} unit="Å" source="experimental" positive={false} />
              <MetricRow label="Local RMSD" value={result.empirical_data.targets.local_rmsd} unit="Å" source="experimental" positive={false} />
              <MetricRow label="Global Backbone RMSD" value={result.empirical_data.targets.global_bb_rmsd} unit="Å" source="experimental" positive={false} />
              <MetricRow label="ΔBSA (Buried Surface Area)" value={result.empirical_data.targets.delta_bsa} unit="Å²" source="experimental" />
              <MetricRow label="ΔSASA Complex" value={result.empirical_data.targets.delta_sasa_complex} unit="Å²" source="experimental" />
              <MetricRow label="ΔMin DNA distance" value={result.empirical_data.targets.delta_min_dna_dist} unit="Å" source="experimental" />
              <MetricRow label="ΔCα-Phosphate distance" value={result.empirical_data.targets.delta_ca_phosphate_dist} unit="Å" source="experimental" />
              <MetricRow label="ΔMajor Groove Width" value={result.empirical_data.targets.delta_major_groove_width} unit="Å" source="experimental" />
              <MetricRow label="ΔMinor Groove Width" value={result.empirical_data.targets.delta_minor_groove_width} unit="Å" source="experimental" />

              {/* Specialists Panel */}
              <div style={{ marginTop: 8 }}>
                <button
                  style={{
                    background: 'none',
                    border: 'none',
                    color: 'var(--text-secondary)',
                    cursor: 'pointer',
                    fontSize: 11,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 4,
                    padding: '4px 0',
                    width: '100%',
                  }}
                  onClick={() => setShowSpecialists(!showSpecialists)}
                >
                  {showSpecialists ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                  <Sparkles size={11} style={{ color: 'var(--accent-cyan)' }} />
                  Specialist Model Predictions & Calibrated Uncertainty (σ)
                </button>

                {showSpecialists && result.empirical_data.specialist_predictions && (
                  <div style={{ paddingLeft: 6, marginTop: 4 }}>
                    {Object.entries(result.empirical_data.specialist_predictions).map(([name, spec]) => (
                      <div key={name} style={{ marginBottom: 6, background: 'rgba(255,255,255,0.02)', padding: '6px 8px', borderRadius: 4 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: 'var(--text-muted)' }}>
                          <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>{name.replace(/_/g, ' ')}</span>
                          <span style={{ fontFamily: 'monospace' }}>{spec.architecture.split('(')[0]}</span>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginTop: 2 }}>
                          <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Internal deform</span>
                          <span style={{ fontSize: 13, fontFamily: 'monospace', fontWeight: 600, color: 'var(--accent-cyan)' }}>
                            {spec.pred_internal_deform != null ? `${spec.pred_internal_deform.toFixed(3)} Å` : 'N/A'}
                            {spec.sigma_calibrated != null && (
                              <span style={{ fontSize: 10, color: 'var(--accent-yellow)', marginLeft: 4 }}>
                                ±{spec.sigma_calibrated.toFixed(3)}
                              </span>
                            )}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 2. Live H5 Tabular Model Prediction (For all protein mutations) */}
          {result.model_predictions.H5_tabular && (
            <div style={{ marginBottom: 12 }}>
              <div className="section-title">
                <Layers size={11} style={{ display: 'inline', marginRight: 4 }} />
                Live Model Inference (H5 Regressor & Remodeling Classifier)
              </div>
              <MetricRow
                label="8Å Internal Deformation"
                value={result.model_predictions.H5_tabular.internal_deformation_8A}
                unit="Å"
                source="model"
                uncertainty={result.model_predictions.H5_tabular.sigma_calibrated}
              />
              <MetricRow
                label="Predicted ΔContacts"
                value={result.model_predictions.H5_tabular.delta_contacts}
                unit="contacts"
                source="model"
              />
              {result.model_predictions.H5_tabular.has_remodeling_prob != null && (
                <MetricRow
                  label="Remodeling probability P(loss/gain)"
                  value={result.model_predictions.H5_tabular.has_remodeling_prob}
                  source="model"
                />
              )}
              <div className="info-box" style={{ marginTop: 6, fontSize: 10 }}>
                <Info size={10} style={{ display: 'inline', marginRight: 4 }} />
                Real-time prediction derived from WT crystal structure coordinates + mutation chemistry deltas.
                Zero mutant coordinates fabricated.
              </div>
            </div>
          )}

          {/* 3. DNA Properties (if DNA mutation) */}
          {result.dna_properties && (
            <div style={{ marginBottom: 12 }}>
              <div className="section-title">DNA Substitution Characterization</div>
              <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginBottom: 4 }}>
                <strong>WT:</strong> {result.dna_properties.wt_base.type} ({result.dna_properties.wt_base.mw} Da) · {result.dna_properties.wt_base.h_donors} donor, {result.dna_properties.wt_base.h_acceptors} acc
              </div>
              <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginBottom: 6 }}>
                <strong>Mutant:</strong> {result.dna_properties.mut_base.type} ({result.dna_properties.mut_base.mw} Da) · {result.dna_properties.mut_base.h_donors} donor, {result.dna_properties.mut_base.h_acceptors} acc
              </div>
              <div className="info-box" style={{ fontSize: 10 }}>{result.dna_properties.note}</div>
            </div>
          )}

          {/* 4. Interface Context */}
          <button
            style={{
              background: 'none',
              border: 'none',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
              fontSize: 11,
              display: 'flex',
              alignItems: 'center',
              gap: 4,
              padding: '4px 0',
            }}
            onClick={() => setShowContext(!showContext)}
          >
            {showContext ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            Interface Geometric Context (WT)
          </button>
          {showContext && result.interface_context && (
            <div style={{ paddingLeft: 8, marginBottom: 8 }}>
              <MetricRow label="Atoms within 8Å radius" value={result.interface_context.n_nearby_atoms} source="model" />
              <MetricRow label="Nearby protein atoms" value={result.interface_context.n_protein_atoms} source="model" />
              <MetricRow label="Nearby DNA atoms" value={result.interface_context.n_dna_atoms} source="model" />
              <MetricRow label="Distance to nearest DNA atom" value={result.interface_context.min_dna_dist} unit="Å" source="model" />
              <div
                style={{
                  fontSize: 11,
                  padding: '5px 0',
                  borderBottom: '1px solid var(--border-dim)',
                  display: 'flex',
                  justifyContent: 'space-between',
                }}
              >
                <span style={{ color: 'var(--text-muted)' }}>Classified at interface?</span>
                <span style={{ color: result.interface_context.at_interface ? 'var(--accent-green)' : 'var(--text-muted)' }}>
                  {result.interface_context.at_interface ? '✓ Yes (<8Å to DNA)' : '✗ No (Buried/Core)'}
                </span>
              </div>
            </div>
          )}

          {/* 5. Chemical Property Deltas */}
          {result.mutation_chemistry && (
            <>
              <button
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--text-secondary)',
                  cursor: 'pointer',
                  fontSize: 11,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 4,
                  padding: '4px 0',
                }}
                onClick={() => setShowChem(!showChem)}
              >
                {showChem ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                Amino Acid Property Deltas (Δ)
              </button>
              {showChem && (
                <div style={{ paddingLeft: 8, marginBottom: 8 }}>
                  {Object.entries(result.mutation_chemistry).map(([k, v]) => (
                    <MetricRow key={k} label={k.replace('delta_', 'Δ ')} value={v as number} source="model" />
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}

const AA1TO3_MAP: Record<string, string> = {
  A: 'Ala', R: 'Arg', N: 'Asn', D: 'Asp', C: 'Cys',
  Q: 'Gln', E: 'Glu', G: 'Gly', H: 'His', I: 'Ile',
  L: 'Leu', K: 'Lys', M: 'Met', F: 'Phe', P: 'Pro',
  S: 'Ser', T: 'Thr', W: 'Trp', Y: 'Tyr', V: 'Val',
};
