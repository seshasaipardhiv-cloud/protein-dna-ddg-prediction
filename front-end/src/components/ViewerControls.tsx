/**
 * ViewerControls.tsx — Precision Floating 3D Toolbar
 *
 * Implements:
 *  - Pure charcoal & lime design system (zero blue)
 *  - Camera operations: Reset View & Fit Structure
 *  - Real representation switches: Cartoon, Ball & Stick, Sticks, Lines, Surface, Spacefill
 *  - Per-chain visibility toggles with protein/DNA distinction
 *  - Intermolecular interaction overlays (Contacts & H-Bonds)
 *  - Technical molecular color legend
 */

import { RotateCcw, Maximize2, Eye, EyeOff, Layers, Activity, Play, Pause, Camera } from 'lucide-react';
import type { ViewerSettings, ChainInfo, RepresentationType } from '../types/api';

const REPRESENTATIONS: { key: RepresentationType; label: string }[] = [
  { key: 'cartoon', label: 'Cartoon + Sticks' },
  { key: 'ball-and-stick', label: 'Ball + Stick' },
  { key: 'stick', label: 'Sidechain Sticks' },
  { key: 'line', label: 'Wireframe' },
  { key: 'surface', label: 'Surface Envelope' },
  { key: 'spacefill', label: 'Spacefill' },
];

interface Props {
  settings: ViewerSettings;
  chains: ChainInfo[];
  isSpinning?: boolean;
  onResetCamera: () => void;
  onOrientAxes?: () => void;
  onTakeScreenshot?: () => void;
  onRepChange: (r: RepresentationType) => void;
  onToggleChain: (chainId: string) => void;
  onToggleHBonds: () => void;
  onToggleContacts: () => void;
  onToggleSpin?: () => void;
}

export default function ViewerControls({
  settings,
  chains,
  isSpinning,
  onResetCamera,
  onOrientAxes,
  onTakeScreenshot,
  onRepChange,
  onToggleChain,
  onToggleHBonds,
  onToggleContacts,
  onToggleSpin,
}: Props) {
  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        background: 'rgba(8, 8, 8, 0.94)',
        border: '1px solid var(--border-dim)',
        borderRadius: 'var(--radius-sm)',
        padding: '10px',
        backdropFilter: 'blur(16px)',
        width: 190,
      }}
    >
      {/* ── Camera Operations ── */}
      <div>
        <div className="label-micro" style={{ marginBottom: 6, display: 'flex', alignItems: 'center', gap: 4 }}>
          <span>Camera</span>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
          <button
            className="btn btn-ghost"
            style={{ fontSize: 9, padding: '5px 4px' }}
            onClick={onResetCamera}
            title="Reset viewport orientation"
          >
            <RotateCcw size={10} /> Reset
          </button>
          <button
            className="btn btn-ghost"
            style={{ fontSize: 9, padding: '5px 4px' }}
            onClick={onOrientAxes || onResetCamera}
            title="Fit and orient molecule to frame"
          >
            <Maximize2 size={10} /> Fit
          </button>
          <button
            className={`btn ${isSpinning ? 'btn-lime' : 'btn-ghost'}`}
            style={{ fontSize: 9, padding: '5px 4px' }}
            onClick={onToggleSpin}
            title="Toggle 360° cinematic auto-spin"
          >
            {isSpinning ? <Pause size={10} /> : <Play size={10} />}
            {isSpinning ? 'Pause' : 'Spin'}
          </button>
          <button
            className="btn btn-ghost"
            style={{ fontSize: 9, padding: '5px 4px' }}
            onClick={onTakeScreenshot}
            title="Export high-resolution PNG snapshot"
          >
            <Camera size={10} /> Snapshot
          </button>
        </div>
      </div>

      <div style={{ height: 1, background: 'var(--border-dim)' }} />

      {/* ── Molecular Representations ── */}
      <div>
        <div className="label-micro" style={{ marginBottom: 6, display: 'flex', alignItems: 'center', gap: 4 }}>
          <Layers size={10} style={{ color: 'var(--text-secondary)' }} />
          <span>Render Mode</span>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          {REPRESENTATIONS.map(({ key, label }) => {
            const isActive = settings.representation === key;
            return (
              <button
                key={key}
                onClick={() => onRepChange(key)}
                style={{
                  background: isActive ? 'var(--accent-lime-dim)' : 'transparent',
                  border: `1px solid ${isActive ? 'var(--border-lime)' : 'transparent'}`,
                  borderRadius: 'var(--radius-xs)',
                  padding: '4px 8px',
                  fontSize: 10,
                  fontFamily: 'var(--font-mono)',
                  fontWeight: isActive ? 700 : 500,
                  color: isActive ? 'var(--accent-lime)' : 'var(--text-secondary)',
                  cursor: 'pointer',
                  textAlign: 'left',
                  transition: 'all 0.10s',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  width: '100%',
                }}
              >
                <span>{label}</span>
                {isActive && <span style={{ fontSize: 8, color: 'var(--accent-lime)' }}>●</span>}
              </button>
            );
          })}
        </div>
      </div>

      {/* ── Chains Visibility ── */}
      {chains.length > 0 && (
        <>
          <div style={{ height: 1, background: 'var(--border-dim)' }} />
          <div>
            <div className="label-micro" style={{ marginBottom: 6, display: 'flex', justifyContent: 'space-between' }}>
              <span>Chains</span>
              <span style={{ color: 'var(--text-dim)' }}>{chains.length} detected</span>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {chains.map((c) => {
                const hidden = settings.hiddenChains.has(c.chain_id);
                const isProtein = c.chain_type === 'protein';
                return (
                  <button
                    key={c.chain_id}
                    onClick={() => onToggleChain(c.chain_id)}
                    title={`${c.chain_id}: ${c.chain_type.toUpperCase()} (${c.n_residues} ${isProtein ? 'res' : 'nt'})`}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 4,
                      padding: '3px 6px',
                      borderRadius: 'var(--radius-xs)',
                      border: `1px solid ${hidden ? 'var(--border-dim)' : isProtein ? 'var(--border-bright)' : 'var(--border-amber)'}`,
                      background: hidden ? 'transparent' : isProtein ? 'var(--bg-surface)' : 'var(--accent-amber-dim)',
                      color: hidden ? 'var(--text-dim)' : isProtein ? 'var(--text-primary)' : 'var(--accent-amber)',
                      fontSize: 10,
                      fontFamily: 'var(--font-mono)',
                      fontWeight: 700,
                      cursor: 'pointer',
                      opacity: hidden ? 0.35 : 1,
                      transition: 'all 0.12s',
                    }}
                  >
                    {hidden ? <EyeOff size={9} /> : <Eye size={9} />}
                    {c.chain_id}
                  </button>
                );
              })}
            </div>
          </div>
        </>
      )}

      <div style={{ height: 1, background: 'var(--border-dim)' }} />

      {/* ── Intermolecular Interactions ── */}
      <div>
        <div className="label-micro" style={{ marginBottom: 6, display: 'flex', alignItems: 'center', gap: 4 }}>
          <Activity size={10} style={{ color: 'var(--text-secondary)' }} />
          <span>Interactions</span>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
          <button
            onClick={onToggleContacts}
            style={{
              background: settings.showContacts ? 'var(--accent-lime-dim)' : 'transparent',
              border: `1px solid ${settings.showContacts ? 'var(--border-lime)' : 'var(--border-dim)'}`,
              borderRadius: 'var(--radius-xs)',
              padding: '4px 8px',
              fontSize: 10,
              fontFamily: 'var(--font-mono)',
              fontWeight: 600,
              cursor: 'pointer',
              color: settings.showContacts ? 'var(--accent-lime)' : 'var(--text-secondary)',
              textAlign: 'left',
              width: '100%',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
            }}
          >
            <span>Interface Contacts</span>
            <span style={{ fontSize: 9 }}>{settings.showContacts ? 'ON' : 'OFF'}</span>
          </button>
          <button
            onClick={onToggleHBonds}
            style={{
              background: settings.showHBonds ? 'var(--accent-amber-dim)' : 'transparent',
              border: `1px solid ${settings.showHBonds ? 'var(--border-amber)' : 'var(--border-dim)'}`,
              borderRadius: 'var(--radius-xs)',
              padding: '4px 8px',
              fontSize: 10,
              fontFamily: 'var(--font-mono)',
              fontWeight: 600,
              cursor: 'pointer',
              color: settings.showHBonds ? 'var(--accent-amber)' : 'var(--text-secondary)',
              textAlign: 'left',
              width: '100%',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
            }}
          >
            <span>Hydrogen Bonds</span>
            <span style={{ fontSize: 9 }}>{settings.showHBonds ? 'ON' : 'OFF'}</span>
          </button>
        </div>
      </div>

      <div style={{ height: 1, background: 'var(--border-dim)' }} />

      {/* ── Technical Legend ── */}
      <div>
        <div className="label-micro" style={{ marginBottom: 5 }}>Molecular Map</div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 3, fontSize: 9, fontFamily: 'var(--font-mono)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#00d4ff', display: 'inline-block' }} />
            <span style={{ color: 'var(--text-secondary)' }}>Protein Subunits</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#ff8800', display: 'inline-block' }} />
            <span style={{ color: 'var(--text-secondary)' }}>DNA Double Helix</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#ff2244', display: 'inline-block' }} />
            <span style={{ color: 'var(--text-secondary)' }}>Mutation Target</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#00ffaa', display: 'inline-block' }} />
            <span style={{ color: 'var(--text-secondary)' }}>Interface Atoms</span>
          </div>
        </div>
      </div>
    </div>
  );
}
