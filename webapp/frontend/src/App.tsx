/**
 * App.tsx — Main application shell
 *
 * Layout:
 *  ┌──────────────────────────────────────┬────────────────────┐
 *  │           3D Viewport (80%)           │ Collapsible panel  │
 *  │        (Mol* fills this area)         │   (side panel)     │
 *  │                                       │                    │
 *  └──────────────────────────────────────┴────────────────────┘
 *
 * Floating overlays:
 *  - Top-left: title + PDB badge
 *  - Bottom-left: viewer controls (representation, chains, overlays)
 *  - Bottom-right: selection info card
 */

import { useState, useRef, useEffect, useCallback } from 'react';
import {
  Dna, ChevronLeft, ChevronRight,
  Microscope, Zap, GitCompare, BarChart3,
  Loader2, Wifi, WifiOff,
} from 'lucide-react';

import MolstarViewer, { type MolstarViewerHandle } from './components/MolstarViewer';
import ViewerControls from './components/ViewerControls';
import LoadPanel from './components/LoadPanel';
import MutationPanel from './components/MutationPanel';
import ComparePanel from './components/ComparePanel';
import MetricsPanel from './components/MetricsPanel';

import type { StructureLoadResult, ViewerSettings, AppTab, RepresentationType, ExamplePair } from './types/api';
import { api } from './api/client';

import './styles/globals.css';

// ── App ────────────────────────────────────────────────────────────────────
export default function App() {
  const viewerRef = useRef<MolstarViewerHandle>(null);

  // Structure state
  const [structure, setStructure] = useState<StructureLoadResult | null>(null);
  const [mutantStructure, setMutantStructure] = useState<StructureLoadResult | null>(null);
  const [isLoadingStructure, setIsLoadingStructure] = useState(false);
  const [activeExample, setActiveExample] = useState<ExamplePair | null>(null);

  // Panel state
  const [panelOpen, setPanelOpen] = useState(true);
  const [activeTab, setActiveTab] = useState<AppTab>('load');

  // Examples
  const [examples, setExamples] = useState<ExamplePair[]>([]);

  // Viewer settings
  const [settings, setSettings] = useState<ViewerSettings>({
    representation: 'cartoon',
    colorMode: 'chain',
    showHBonds: false,
    showContacts: false,
    hiddenChains: new Set(),
    highlightMutation: false,
  });

  // Selection info
  const [selection, setSelection] = useState<{ chain: string; resseq: number; resname: string } | null>(null);

  // Backend status
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  // ── Check backend on mount ───────────────────────────────────────────────
  useEffect(() => {
    api.health().then(() => setBackendOnline(true)).catch(() => setBackendOnline(false));
    api.getExamples().then(setExamples).catch(console.warn);
  }, []);

  // ── Structure loaded callback ────────────────────────────────────────────
  const handleStructureLoad = useCallback(async (result: StructureLoadResult, example?: ExamplePair | null) => {
    setStructure(result);
    setMutantStructure(null);
    setSelection(null);
    setActiveExample(example ?? null);
    setSettings((prev) => ({ ...prev, hiddenChains: new Set(), highlightMutation: false, showContacts: false, showHBonds: false }));

    if (viewerRef.current) {
      const label = result.pdb_id || result.filename || 'structure';
      await viewerRef.current.loadPdb(result.pdb_text, label, result.summary.chains);
    }
    // Switch to mutate tab after loading
    setActiveTab('mutate');
  }, []);

  // ── Viewer control handlers ───────────────────────────────────────────────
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

  // ── Tabs config ───────────────────────────────────────────────────────────
  const tabs: { id: AppTab; label: string; icon: React.ReactNode }[] = [
    { id: 'load', label: 'Structure', icon: <Microscope size={14} /> },
    { id: 'mutate', label: 'Mutation', icon: <Zap size={14} /> },
    { id: 'compare', label: 'Compare', icon: <GitCompare size={14} /> },
    { id: 'metrics', label: 'Metrics', icon: <BarChart3 size={14} /> },
  ];

  const chains = structure?.summary.chains ?? [];

  return (
    <div style={{ display: 'flex', width: '100%', height: '100%', position: 'relative', background: '#000' }}>

      {/* ── 3D Viewport ────────────────────────────────────────────────────── */}
      <div style={{ flex: 1, position: 'relative', overflow: 'hidden' }}>
        <MolstarViewer
          ref={viewerRef}
          settings={settings}
          onSelectionChange={setSelection}
        />

        {/* Empty state overlay */}
        {!structure && !isLoadingStructure && (
          <div style={{
            position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column',
            alignItems: 'center', justifyContent: 'center', pointerEvents: 'none',
          }}>
            <Dna size={64} style={{ color: 'rgba(0,212,255,0.12)', marginBottom: 20 }} />
            <div style={{ fontSize: 18, fontWeight: 600, color: 'rgba(255,255,255,0.12)', marginBottom: 8 }}>
              No structure loaded
            </div>
            <div style={{ fontSize: 13, color: 'rgba(255,255,255,0.06)' }}>
              Select an example or enter a PDB ID in the Structure panel →
            </div>
          </div>
        )}

        {/* Loading spinner */}
        {isLoadingStructure && (
          <div style={{
            position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column',
            alignItems: 'center', justifyContent: 'center',
            background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(4px)',
          }}>
            <Loader2 size={40} style={{ color: 'var(--accent-cyan)', animation: 'spin 1s linear infinite' }} />
            <div style={{ fontSize: 14, color: 'var(--accent-cyan)', marginTop: 14, letterSpacing: '0.05em' }}>
              Loading structure…
            </div>
          </div>
        )}

        {/* Title badge (top-left) */}
        <div style={{
          position: 'absolute', top: 16, left: 16,
          display: 'flex', alignItems: 'center', gap: 10,
          pointerEvents: 'none',
        }}>
          <div style={{
            display: 'flex', alignItems: 'center', gap: 8,
            background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(12px)',
            border: '1px solid var(--border-dim)', borderRadius: 8,
            padding: '6px 12px',
          }}>
            <Dna size={16} style={{ color: 'var(--accent-cyan)' }} />
            <span style={{ fontSize: 12, fontWeight: 700, letterSpacing: '0.08em', color: 'var(--text-primary)' }}>
              PROTEIN–DNA EXPLORER
            </span>
            {structure && (
              <span style={{
                fontFamily: 'monospace', fontSize: 13, fontWeight: 700,
                color: 'var(--accent-cyan)', marginLeft: 4,
              }}>
                {structure.pdb_id || structure.filename}
              </span>
            )}
          </div>

          {/* Backend status */}
          <div style={{
            background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(12px)',
            border: '1px solid var(--border-dim)', borderRadius: 8, padding: '6px 10px',
            display: 'flex', alignItems: 'center', gap: 5,
          }}>
            {backendOnline === null
              ? <><span className="spinner" style={{ width: 12, height: 12 }} /><span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Connecting…</span></>
              : backendOnline
              ? <><Wifi size={12} style={{ color: 'var(--accent-green)' }} /><span style={{ fontSize: 11, color: 'var(--accent-green)' }}>Backend online</span></>
              : <><WifiOff size={12} style={{ color: 'var(--accent-red)' }} /><span style={{ fontSize: 11, color: 'var(--accent-red)' }}>Backend offline</span></>
            }
          </div>
        </div>

        {/* Viewer controls (bottom-left floating) */}
        <div style={{
          position: 'absolute', bottom: 16, left: 16,
          width: 180, zIndex: 10,
        }}>
          <ViewerControls
            settings={settings}
            chains={chains}
            onResetCamera={() => viewerRef.current?.resetCamera()}
            onRepChange={handleRepChange}
            onToggleChain={handleToggleChain}
            onToggleHBonds={handleToggleHBonds}
            onToggleContacts={handleToggleContacts}
          />
        </div>

        {/* Selection info (bottom-right floating) */}
        {selection && (
          <div style={{
            position: 'absolute', bottom: 16, right: panelOpen ? 356 : 16,
            transition: 'right 0.3s ease',
            background: 'var(--bg-panel)', border: '1px solid var(--border-glow)',
            borderRadius: 8, padding: '8px 12px', backdropFilter: 'blur(20px)',
          }}>
            <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 3 }}>SELECTED</div>
            <div style={{ fontFamily: 'monospace', fontSize: 14, fontWeight: 700, color: 'var(--accent-cyan)' }}>
              {selection.chain}:{selection.resname} {selection.resseq}
            </div>
            <button
              className="btn btn-ghost"
              style={{ fontSize: 10, marginTop: 4, padding: '2px 8px' }}
              onClick={() => handleFocusResidue(selection.chain, selection.resseq)}
            >
              Focus
            </button>
          </div>
        )}
      </div>

      {/* ── Side panel ─────────────────────────────────────────────────────── */}
      <div style={{
        width: panelOpen ? 340 : 0,
        minWidth: panelOpen ? 340 : 0,
        overflow: 'hidden',
        transition: 'all 0.3s ease',
        position: 'relative',
        background: 'rgba(4,4,12,0.97)',
        borderLeft: '1px solid var(--border-dim)',
      }}>
        {panelOpen && (
          <div style={{ width: 340, height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
            {/* Tab bar */}
            <div style={{
              display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)',
              borderBottom: '1px solid var(--border-dim)', flexShrink: 0,
            }}>
              {tabs.map(({ id, label, icon }) => (
                <button
                  key={id}
                  onClick={() => setActiveTab(id)}
                  style={{
                    display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 3,
                    padding: '10px 4px', border: 'none', background: 'transparent',
                    borderBottom: `2px solid ${activeTab === id ? 'var(--accent-cyan)' : 'transparent'}`,
                    color: activeTab === id ? 'var(--accent-cyan)' : 'var(--text-muted)',
                    cursor: 'pointer', fontSize: 10, fontWeight: 600,
                    letterSpacing: '0.06em', textTransform: 'uppercase',
                    transition: 'all 0.15s',
                  }}
                >
                  {icon}
                  {label}
                </button>
              ))}
            </div>

            {/* Panel content */}
            <div style={{ flex: 1, overflowY: 'auto', padding: 14 }}>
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
                      await viewerRef.current.loadPdb(r.pdb_text, r.pdb_id || 'mutant');
                    }
                  }}
                />
              )}
              {activeTab === 'metrics' && <MetricsPanel />}
            </div>
          </div>
        )}
      </div>

      {/* Panel toggle button */}
      <button
        onClick={() => setPanelOpen((p) => !p)}
        style={{
          position: 'absolute',
          right: panelOpen ? 340 : 0,
          top: '50%', transform: 'translateY(-50%)',
          transition: 'right 0.3s ease',
          background: 'rgba(8,8,20,0.9)', border: '1px solid var(--border-dim)',
          borderRight: 'none', borderRadius: '8px 0 0 8px',
          padding: '12px 5px', cursor: 'pointer', color: 'var(--text-secondary)',
          zIndex: 20,
        }}
        title={panelOpen ? 'Hide panel' : 'Show panel'}
      >
        {panelOpen ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
      </button>

      <style>{`
        @keyframes spin { to { transform: rotate(360deg); } }
      `}</style>
    </div>
  );
}
