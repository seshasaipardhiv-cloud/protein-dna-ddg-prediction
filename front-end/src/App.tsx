/**
 * App.tsx — STRUCTURE LAB // Protein–DNA Perturbation Engine
 *
 * Elite, cinematic scientific workstation for protein-DNA structural perturbation analysis.
 * Built on Mol* 3D molecular viewer with zero blue in the UI.
 * Pure black (#000000), neutral charcoal (#080808 / #0D0D0D), and electric lime (#D7FF3F) accents.
 */

import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  RotateCcw,
  Sliders,
  ChevronRight,
  ChevronLeft,
  ChevronUp,
  ChevronDown,
  Layers,
  Database,
  Zap,
  GitCompare,
  BarChart2,
  Activity,
  Terminal,
  Compass,
  AlertCircle,
  CheckCircle2,
  Maximize2,
  Atom,
} from 'lucide-react';

import MolstarViewer, { type MolstarViewerHandle } from './components/MolstarViewer';
import LoadPanel from './components/LoadPanel';
import MutationPanel from './components/MutationPanel';
import ComparePanel from './components/ComparePanel';
import MetricsPanel from './components/MetricsPanel';
import ViewerControls from './components/ViewerControls';

import type {
  StructureLoadResult,
  ViewerSettings,
  AppTab,
  RepresentationType,
  ExamplePair,
} from './types/api';
import { api, DEFAULT_EXAMPLES } from './api/client';

import './styles/globals.css';

export default function App() {
  const viewerRef = useRef<MolstarViewerHandle>(null);

  // ── Structure State ──
  const [structure, setStructure] = useState<StructureLoadResult | null>(null);
  const [mutantStructure, setMutantStructure] = useState<StructureLoadResult | null>(null);
  const [isLoadingStructure, setIsLoadingStructure] = useState(false);
  const [activeExample, setActiveExample] = useState<ExamplePair | null>(null);

  // ── Real Atomic Interactions & Live Telemetry ──
  const [interactions, setInteractions] = useState<{ n_contacts: number; n_hbonds: number } | null>(null);
  const [isSpinning, setIsSpinning] = useState(false);
  const [targetForMutation, setTargetForMutation] = useState<{ chain: string; resseq: number; resname: string } | null>(null);

  // ── UI States ──
  const [panelOpen, setPanelOpen] = useState(true);
  const [activeTab, setActiveTab] = useState<AppTab>('load');
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [showControls, setShowControls] = useState(true);

  // ── Examples & Server State ──
  const [examples, setExamples] = useState<ExamplePair[]>([]);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  // ── Viewer Settings ──
  const [settings, setSettings] = useState<ViewerSettings>({
    representation: 'cartoon',
    colorMode: 'chain',
    showHBonds: false,
    showContacts: false,
    hiddenChains: new Set(),
    highlightMutation: false,
  });

  // ── Selection Inspector ──
  const [selection, setSelection] = useState<{ chain: string; resseq: number; resname: string } | null>(null);

  // ── Structure Loaded Handler ──
  const handleStructureLoad = useCallback(async (result: StructureLoadResult, example?: ExamplePair | null) => {
    setStructure(result);
    setMutantStructure(null);
    setSelection(null);
    setTargetForMutation(null);
    setActiveExample(example ?? null);
    setSettings((prev) => ({
      ...prev,
      hiddenChains: new Set(),
      highlightMutation: false,
      showContacts: false,
      showHBonds: false,
      representation: 'cartoon',
    }));

    // Fetch real BioPython interface interactions
    if (result.pdb_id) {
      api.computeInteractions({ pdb_id: result.pdb_id })
        .then((res) => setInteractions({ n_contacts: res.n_contacts, n_hbonds: res.n_hbonds }))
        .catch(() => setInteractions(null));
    } else {
      setInteractions(null);
    }

    const label = result.pdb_id || result.filename || 'structure';
    if (viewerRef.current) {
      try {
        await viewerRef.current.loadPdb(result.pdb_text, label, result.summary.chains);
      } catch (err) {
        console.error('Failed to load PDB into viewer:', err);
      }
    } else {
      setTimeout(() => {
        if (viewerRef.current) {
          viewerRef.current.loadPdb(result.pdb_text, label, result.summary.chains).catch(console.error);
        }
      }, 300);
    }
    setActiveTab('mutate');
  }, []);

  // ── Initial Health, Examples Check & Auto-load Primary Complex ──
  useEffect(() => {
    api.health().then(() => setBackendOnline(true)).catch(() => setBackendOnline(false));
    api.getExamples().then((exs) => {
      const list = exs && exs.length > 0 ? exs : DEFAULT_EXAMPLES;
      setExamples(list);
      if (list && list.length > 0) {
        const first = list[0];
        setIsLoadingStructure(true);
        api.fetchStructure(first.WT_PDB)
          .then((res) => handleStructureLoad(res, first))
          .catch((err) => console.warn('Auto-load initial complex:', err))
          .finally(() => setIsLoadingStructure(false));
      }
    }).catch((err) => {
      console.warn('Initial load:', err);
      const first = DEFAULT_EXAMPLES[0];
      setExamples(DEFAULT_EXAMPLES);
      setIsLoadingStructure(true);
      api.fetchStructure(first.WT_PDB)
        .then((res) => handleStructureLoad(res, first))
        .catch(console.warn)
        .finally(() => setIsLoadingStructure(false));
    });
  }, [handleStructureLoad]);

  // ── Viewer Controls Handlers ──
  const handleRepChange = useCallback((rep: RepresentationType) => {
    setSettings((prev) => ({ ...prev, representation: rep }));
    viewerRef.current?.setRepresentation(rep);
  }, []);

  const handleToggleChain = useCallback((chainId: string) => {
    setSettings((prev) => {
      const next = new Set(prev.hiddenChains);
      const nowHidden = !next.has(chainId);
      nowHidden ? next.add(chainId) : next.delete(chainId);
      viewerRef.current?.setChainVisibility(chainId, !nowHidden);
      return { ...prev, hiddenChains: next };
    });
  }, []);

  const handleToggleHBonds = useCallback(() => {
    setSettings((prev) => {
      const next = !prev.showHBonds;
      viewerRef.current?.toggleInterfaceHighlight(next || prev.showContacts);
      return { ...prev, showHBonds: next };
    });
  }, []);

  const handleToggleContacts = useCallback(() => {
    setSettings((prev) => {
      const next = !prev.showContacts;
      viewerRef.current?.toggleInterfaceHighlight(next || prev.showHBonds);
      return { ...prev, showContacts: next };
    });
  }, []);

  const handleMutationHighlight = useCallback((chain: string, resseq: number, show: boolean) => {
    viewerRef.current?.highlightMutation(chain, resseq, show);
    setSettings((prev) => ({ ...prev, highlightMutation: show }));
  }, []);

  const handleFocusResidue = useCallback((chain: string, resseq: number) => {
    viewerRef.current?.focusResidue(chain, resseq);
  }, []);

  const handleToggleSpin = useCallback(() => {
    setIsSpinning((prev) => {
      const next = !prev;
      viewerRef.current?.toggleSpin(next);
      return next;
    });
  }, []);

  const handleTargetInMutation = useCallback((sel: { chain: string; resseq: number; resname: string }) => {
    setTargetForMutation(sel);
    setActiveTab('mutate');
  }, []);

  const handleSwitchStructure = useCallback(async (res: StructureLoadResult) => {
    if (viewerRef.current) {
      const label = res.pdb_id || res.filename || 'structure';
      await viewerRef.current.loadPdb(res.pdb_text, label, res.summary.chains);
    }
  }, []);

  // ── Tab Config ──
  const tabs: { id: AppTab; num: string; label: string; icon: React.ReactNode }[] = [
    { id: 'load', num: '01', label: 'STRUCTURE', icon: <Database size={12} /> },
    { id: 'mutate', num: '02', label: 'MUTATION', icon: <Zap size={12} /> },
    { id: 'compare', num: '03', label: 'COMPARE', icon: <GitCompare size={12} /> },
    { id: 'metrics', num: '04', label: 'BENCHMARK', icon: <BarChart2 size={12} /> },
  ];

  const chains = structure?.summary.chains ?? [];
  const proteinChains = chains.filter((c) => c.chain_type === 'protein');
  const dnaChains = chains.filter((c) => c.chain_type === 'dna');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', width: '100%', height: '100%', background: '#000000', overflow: 'hidden' }}>

      {/* ── 1. Top Cinematic Command Navigation Bar ── */}
      <header
        style={{
          height: 'var(--nav-height)',
          background: '#000000',
          borderBottom: '1px solid var(--border-dim)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 16px',
          flexShrink: 0,
          zIndex: 40,
        }}
      >
        {/* Left: Brand Mark & Title */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          {/* Stylized Helix Glyph */}
          <div
            style={{
              width: 26,
              height: 26,
              background: 'var(--bg-surface)',
              border: '1px solid var(--border-default)',
              borderRadius: 'var(--radius-xs)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <div style={{ width: 10, height: 10, border: '2px solid var(--accent-lime)', borderRadius: 2, transform: 'rotate(45deg)' }} />
          </div>

          <div style={{ display: 'flex', alignItems: 'baseline', gap: 8 }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 800, letterSpacing: '0.08em', color: '#FFFFFF' }}>
              STRUCTURE LAB
            </span>
            <span style={{ fontSize: 9, fontFamily: 'var(--font-mono)', color: 'var(--accent-lime)', fontWeight: 700 }}>●</span>
            <span style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-muted)', letterSpacing: '0.12em' }}>
              PROTEIN–DNA PERTURBATION ENGINE
            </span>
          </div>

          {/* Active Structure Tag */}
          {structure && (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                padding: '3px 8px',
                background: 'var(--bg-panel-elevated)',
                border: '1px solid var(--border-dim)',
                borderRadius: 'var(--radius-xs)',
                marginLeft: 8,
              }}
            >
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 700, color: 'var(--accent-lime)' }}>
                {structure.pdb_id || structure.filename}
              </span>
              <span style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                {proteinChains.length} PROT · {dnaChains.length} DNA
              </span>
              {activeExample && (
                <span className="badge-tech badge-gold" style={{ fontSize: 8 }}>
                  {activeExample.protein_family}
                </span>
              )}
            </div>
          )}
        </div>

        {/* Center / Status Pills */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {structure ? (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                fontSize: 10,
                fontFamily: 'var(--font-mono)',
                color: mutantStructure ? 'var(--accent-amber)' : 'var(--accent-lime)',
              }}
            >
              <span style={{ width: 6, height: 6, borderRadius: '50%', background: mutantStructure ? 'var(--accent-amber)' : 'var(--accent-lime)' }} />
              <span>{mutantStructure ? 'MUTANT SUPERPOSITION ACTIVE' : 'WT REFERENCE LOADED'}</span>
            </div>
          ) : (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
              <span>○ NO COMPLEX MOUNTED</span>
            </div>
          )}
        </div>

        {/* Right: Console Toggle & Backend Health */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {/* Drawer Console Toggle */}
          <button
            className={`btn ${consoleOpen ? 'btn-ghost active' : 'btn-ghost'}`}
            style={{ fontSize: 10, padding: '4px 8px' }}
            onClick={() => setConsoleOpen(!consoleOpen)}
          >
            <Terminal size={11} />
            <span>CONSOLE</span>
            {consoleOpen ? <ChevronDown size={11} /> : <ChevronUp size={11} />}
          </button>

          {/* Engine Status Pill */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 5,
              padding: '3px 8px',
              borderRadius: 'var(--radius-xs)',
              background: backendOnline ? 'var(--accent-lime-dim)' : 'var(--accent-red-dim)',
              border: `1px solid ${backendOnline ? 'var(--border-lime)' : 'var(--border-red)'}`,
            }}
          >
            <span style={{ width: 5, height: 5, borderRadius: '50%', background: backendOnline ? 'var(--accent-lime)' : 'var(--accent-red)' }} />
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 9, fontWeight: 700, color: backendOnline ? 'var(--accent-lime)' : 'var(--accent-red)' }}>
              {backendOnline ? 'ENGINE ONLINE' : 'ENGINE OFFLINE'}
            </span>
          </div>

          {/* Sidebar Toggle Button */}
          <button
            className="btn btn-ghost"
            style={{ padding: '5px 8px' }}
            onClick={() => setPanelOpen(!panelOpen)}
            title={panelOpen ? 'Collapse side panel' : 'Expand side panel'}
          >
            {panelOpen ? <ChevronRight size={13} /> : <ChevronLeft size={13} />}
          </button>
        </div>
      </header>

      {/* ── 2. Main Workspace Layout ── */}
      <div style={{ display: 'flex', flex: 1, position: 'relative', overflow: 'hidden' }}>

        {/* ── Left / Center 3D Molecular Viewport ── */}
        <main style={{ flex: 1, position: 'relative', overflow: 'hidden', background: '#000000' }}>
          {/* 3D Mol* Canvas */}
          <MolstarViewer
            ref={viewerRef}
            settings={settings}
            onSelectionChange={setSelection}
          />

          {/* Viewport Top-Left: Structural Metadata HUD */}
          {structure && (
            <div
              className="hud-panel"
              style={{
                position: 'absolute',
                top: 14,
                left: 14,
                zIndex: 20,
                display: 'flex',
                flexDirection: 'column',
                gap: 4,
                minWidth: 180,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 800, color: 'var(--accent-lime)' }}>
                  {structure.pdb_id || structure.filename}
                </span>
                <span className="badge-tech badge-neutral" style={{ fontSize: 8 }}>
                  {structure.summary.n_models} MODEL
                </span>
              </div>
              <div style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
                {structure.summary.total_atoms.toLocaleString()} ATOMS · {structure.summary.chains.length} CHAINS
              </div>
              <div style={{ display: 'flex', gap: 4, marginTop: 2 }}>
                {structure.summary.chains.map((c) => (
                  <span
                    key={c.chain_id}
                    style={{
                      fontSize: 9,
                      fontFamily: 'var(--font-mono)',
                      color: c.chain_type === 'protein' ? 'var(--text-primary)' : 'var(--accent-amber)',
                      background: 'var(--bg-surface)',
                      padding: '1px 4px',
                      borderRadius: 2,
                    }}
                  >
                    {c.chain_id}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Viewport Top-Right: Active Overlays & Live Telemetry Badge */}
          {structure && (
            <div
              className="hud-panel"
              style={{
                position: 'absolute',
                top: 14,
                right: 14,
                zIndex: 20,
                display: 'flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              {interactions && (
                <>
                  <button
                    className={`badge-tech ${settings.showContacts ? 'badge-lime' : 'badge-neutral'}`}
                    style={{ cursor: 'pointer', border: 'none' }}
                    onClick={handleToggleContacts}
                    title="Toggle interface contacts highlight"
                  >
                    CONTACTS: {interactions.n_contacts}
                  </button>
                  <button
                    className={`badge-tech ${settings.showHBonds ? 'badge-gold' : 'badge-neutral'}`}
                    style={{ cursor: 'pointer', border: 'none' }}
                    onClick={handleToggleHBonds}
                    title="Toggle hydrogen bonds highlight"
                  >
                    H-BONDS: {interactions.n_hbonds}
                  </button>
                </>
              )}
              {isSpinning && <span className="badge-tech badge-lime">SPIN ACTIVE</span>}
              {settings.highlightMutation && <span className="badge-tech badge-red">MUTATION RETICLE</span>}
            </div>
          )}

          {/* Viewport Empty State (when no structure is loaded) */}
          {!structure && !isLoadingStructure && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                background: 'radial-gradient(circle at center, #080808 0%, #000000 70%)',
                zIndex: 10,
                pointerEvents: 'none',
              }}
            >
              <div
                style={{
                  width: 80,
                  height: 80,
                  border: '1px dashed var(--border-default)',
                  borderRadius: '50%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginBottom: 16,
                }}
              >
                <Atom size={36} style={{ color: 'var(--accent-lime)', opacity: 0.8 }} />
              </div>
              <h2 style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, letterSpacing: '0.08em', marginBottom: 6 }}>
                STANDBY // WORKSTATION READY
              </h2>
              <p style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: 16 }}>
                Load a protein–DNA complex from the sidebar catalog to begin inspection.
              </p>
              <div style={{ display: 'flex', gap: 8, pointerEvents: 'auto' }}>
                <button
                  className="btn btn-lime"
                  onClick={() => {
                    const firstEx = (examples && examples.length > 0 ? examples : DEFAULT_EXAMPLES)[0];
                    if (firstEx) {
                      setIsLoadingStructure(true);
                      api.fetchStructure(firstEx.WT_PDB).then((r) => handleStructureLoad(r, firstEx)).finally(() => setIsLoadingStructure(false));
                    }
                  }}
                >
                  <Database size={12} /> LOAD GOLD EXAMPLE (3QNO)
                </button>
              </div>
            </div>
          )}

          {/* Viewport Bottom-Left: Floating Toolbar */}
          {structure && showControls && (
            <div style={{ position: 'absolute', bottom: consoleOpen ? 210 : 16, left: 14, zIndex: 30, transition: 'bottom 0.2s' }}>
              <ViewerControls
                settings={settings}
                chains={chains}
                isSpinning={isSpinning}
                onResetCamera={() => viewerRef.current?.resetCamera()}
                onOrientAxes={() => viewerRef.current?.orientAxes()}
                onTakeScreenshot={() => viewerRef.current?.takeScreenshot(`structure_${structure?.pdb_id || 'complex'}.png`)}
                onRepChange={handleRepChange}
                onToggleChain={handleToggleChain}
                onToggleHBonds={handleToggleHBonds}
                onToggleContacts={handleToggleContacts}
                onToggleSpin={handleToggleSpin}
              />
            </div>
          )}

          {/* Viewport Bottom-Right: Selected Residue / Nucleotide Reticle */}
          {selection && (
            <div
              className="hud-panel"
              style={{
                position: 'absolute',
                bottom: consoleOpen ? 210 : 16,
                right: 14,
                zIndex: 30,
                transition: 'bottom 0.2s',
                minWidth: 190,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 }}>
                <span className="label-micro" style={{ color: 'var(--accent-lime)' }}>Reticle Target</span>
                <span className="badge-tech badge-neutral" style={{ fontSize: 8 }}>INSPECTED</span>
              </div>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 2 }}>
                {selection.chain}:{selection.resname} #{selection.resseq}
              </div>
              <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: 8 }}>
                {chains.find((c) => c.chain_id === selection.chain)?.chain_type === 'dna' ? 'DNA Nucleotide' : 'Protein Residue'}
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  className="btn btn-ghost"
                  style={{ fontSize: 9, padding: '4px 6px', flex: 1 }}
                  onClick={() => handleFocusResidue(selection.chain, selection.resseq)}
                >
                  <Maximize2 size={10} /> Focus
                </button>
                <button
                  className="btn btn-lime"
                  style={{ fontSize: 9, padding: '4px 6px', flex: 1 }}
                  onClick={() => handleTargetInMutation(selection)}
                >
                  <Zap size={10} /> Mutate
                </button>
              </div>
            </div>
          )}

          {/* ── 3. Bottom Expandable Scientific Console Drawer ── */}
          {consoleOpen && (
            <div
              style={{
                position: 'absolute',
                bottom: 0,
                left: 0,
                right: 0,
                height: 190,
                background: 'rgba(8, 8, 8, 0.98)',
                borderTop: '1px solid var(--border-default)',
                backdropFilter: 'blur(20px)',
                zIndex: 35,
                display: 'flex',
                flexDirection: 'column',
                padding: '10px 16px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <Terminal size={12} style={{ color: 'var(--accent-lime)' }} />
                  <span className="label-technical" style={{ color: 'var(--text-primary)' }}>
                    ANALYSIS TELEMETRY & SPECIALIST CONSENSUS CONSOLE
                  </span>
                </div>
                <button
                  className="btn btn-ghost"
                  style={{ fontSize: 9, padding: '2px 6px' }}
                  onClick={() => setConsoleOpen(false)}
                >
                  MINIMIZE
                </button>
              </div>

              {/* 3-Column Telemetry Grid */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 12, flex: 1, overflowY: 'auto' }}>
                {/* Column 1: Model Registry */}
                <div style={{ background: 'var(--bg-pure)', border: '1px solid var(--border-dim)', padding: 8, borderRadius: 'var(--radius-xs)' }}>
                  <div className="label-micro" style={{ marginBottom: 4, color: 'var(--accent-lime)' }}>Model Specialist Architecture</div>
                  <div style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 3 }}>
                    <div>• <strong>Model V0</strong>: Structure-ViT Small-A (P2 radial encoding)</div>
                    <div>• <strong>Model G4</strong>: Geometry-ViT Small-A (5 distance bins)</div>
                    <div>• <strong>Model H5</strong>: HistGradientBoosting (76 multiscale features)</div>
                    <div>• <strong>Model R3</strong>: Softmax Gating Router Ensemble</div>
                  </div>
                </div>

                {/* Column 2: Reference Complex Target Definition */}
                <div style={{ background: 'var(--bg-pure)', border: '1px solid var(--border-dim)', padding: 8, borderRadius: 'var(--radius-xs)' }}>
                  <div className="label-micro" style={{ marginBottom: 4, color: 'var(--accent-amber)' }}>Target Coordinate Rigor</div>
                  <div style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 3 }}>
                    <div>• Alignment: Full Kabsch Cα & Nucleic P coordinate alignment</div>
                    <div>• Hydrogen bonds: Distance window [2.3Å – 3.5Å] between N/O pairs</div>
                    <div>• Interface Contacts: Heavy-atom cutoff ≤ 4.0Å</div>
                    <div>• Local Deformation: 8Å spherical neighborhood around Cα</div>
                  </div>
                </div>

                {/* Column 3: Active Status */}
                <div style={{ background: 'var(--bg-pure)', border: '1px solid var(--border-dim)', padding: 8, borderRadius: 'var(--radius-xs)' }}>
                  <div className="label-micro" style={{ marginBottom: 4, color: 'var(--text-primary)' }}>Session Environment</div>
                  <div style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 3 }}>
                    <div>• Backend: FastAPI 0.143 (Python 3.11)</div>
                    <div>• 3D Engine: Mol* 4.18 (WebGL2 postprocessing)</div>
                    <div>• Benchmark: 303 Pairs Grouped Held-Out CV</div>
                    <div>• Active Preset: Saturated Atomistic Cartoon+Sticks</div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </main>

        {/* ── 4. Professional Analysis Sidebar ── */}
        <aside
          style={{
            width: panelOpen ? 'var(--sidebar-width)' : 0,
            minWidth: panelOpen ? 'var(--sidebar-width)' : 0,
            overflow: 'hidden',
            transition: 'all 0.25s cubic-bezier(0.16, 1, 0.3, 1)',
            position: 'relative',
            background: 'var(--bg-panel)',
            borderLeft: panelOpen ? '1px solid var(--border-dim)' : 'none',
            display: 'flex',
            flexDirection: 'column',
            zIndex: 30,
          }}
        >
          {panelOpen && (
            <div style={{ width: 'var(--sidebar-width)', height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
              {/* Tab Navigation Header */}
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, 1fr)',
                  borderBottom: '1px solid var(--border-dim)',
                  background: '#000000',
                  flexShrink: 0,
                }}
              >
                {tabs.map(({ id, num, label, icon }) => {
                  const isActive = activeTab === id;
                  return (
                    <button
                      key={id}
                      onClick={() => setActiveTab(id)}
                      style={{
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        gap: 2,
                        padding: '10px 4px',
                        border: 'none',
                        background: 'transparent',
                        borderBottom: `2px solid ${isActive ? 'var(--accent-lime)' : 'transparent'}`,
                        color: isActive ? 'var(--accent-lime)' : 'var(--text-muted)',
                        cursor: 'pointer',
                        fontSize: 9,
                        fontFamily: 'var(--font-mono)',
                        fontWeight: 700,
                        letterSpacing: '0.06em',
                        transition: 'all 0.12s',
                      }}
                    >
                      <span style={{ fontSize: 8, opacity: 0.6 }}>{num}</span>
                      <span style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
                        {icon}
                        {label}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Tab Panel Body */}
              <div style={{ flex: 1, overflowY: 'auto', padding: '14px' }}>
                {activeTab === 'load' && (
                  <LoadPanel
                    examples={examples}
                    onLoad={handleStructureLoad}
                    isLoading={isLoadingStructure}
                    setIsLoading={setIsLoadingStructure}
                  />
                )}

                {activeTab === 'mutate' && (
                  <MutationPanel
                    structure={structure}
                    activeExample={activeExample}
                    targetedSelection={targetForMutation}
                    onMutationHighlight={handleMutationHighlight}
                    onFocusResidue={handleFocusResidue}
                  />
                )}

                {activeTab === 'compare' && (
                  <ComparePanel
                    wtStructure={structure}
                    onLoadMutant={async (r) => {
                      setMutantStructure(r);
                      if (viewerRef.current) {
                        await viewerRef.current.loadPdb(r.pdb_text, r.pdb_id || 'mutant', r.summary.chains);
                      }
                    }}
                    onSwitchStructure={handleSwitchStructure}
                  />
                )}

                {activeTab === 'metrics' && <MetricsPanel />}
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
