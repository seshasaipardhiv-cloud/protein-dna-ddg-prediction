/**
 * ViewerControls.tsx — Floating toolbar for 3D viewer
 * Camera reset, representation toggle, chain visibility, color scheme
 */

import { RotateCcw, Eye, EyeOff, Layers } from 'lucide-react';
import type { ViewerSettings, ChainInfo, RepresentationType } from '../types/api';

const REPRESENTATIONS: { key: RepresentationType; label: string }[] = [
  { key: 'cartoon', label: 'Cartoon' },
  { key: 'ball-and-stick', label: 'Ball+Stick' },
  { key: 'stick', label: 'Sticks' },
  { key: 'line', label: 'Lines' },
  { key: 'surface', label: 'Surface' },
  { key: 'spacefill', label: 'Spacefill' },
];

interface Props {
  settings: ViewerSettings;
  chains: ChainInfo[];
  onResetCamera: () => void;
  onRepChange: (r: RepresentationType) => void;
  onToggleChain: (chainId: string) => void;
  onToggleHBonds: () => void;
  onToggleContacts: () => void;
}

export default function ViewerControls({
  settings, chains, onResetCamera, onRepChange,
  onToggleChain, onToggleHBonds, onToggleContacts,
}: Props) {
  return (
    <div style={{
      display: 'flex', flexDirection: 'column', gap: 8,
      background: 'var(--bg-panel)', border: '1px solid var(--border-dim)',
      borderRadius: 'var(--radius-lg)', padding: 10, backdropFilter: 'blur(20px)',
    }}>
      {/* Camera */}
      <div>
        <div className="label-xs" style={{ marginBottom: 5 }}>Camera</div>
        <button className="btn btn-ghost" style={{ width: '100%', justifyContent: 'center' }} onClick={onResetCamera}>
          <RotateCcw size={13} /> Reset View
        </button>
      </div>

      <div className="sep" />

      {/* Representations */}
      <div>
        <div className="label-xs" style={{ marginBottom: 5 }}>
          <Layers size={10} style={{ display: 'inline', marginRight: 4 }} />
          Representation
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
          {REPRESENTATIONS.map(({ key, label }) => (
            <button
              key={key}
              onClick={() => onRepChange(key)}
              style={{
                background: settings.representation === key
                  ? 'rgba(0,212,255,0.12)' : 'transparent',
                border: `1px solid ${settings.representation === key ? 'var(--accent-cyan)' : 'transparent'}`,
                borderRadius: 4, padding: '4px 8px', fontSize: 11,
                color: settings.representation === key ? 'var(--accent-cyan)' : 'var(--text-secondary)',
                cursor: 'pointer', textAlign: 'left', transition: 'all 0.12s',
                width: '100%',
              }}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Chains */}
      {chains.length > 0 && (
        <>
          <div className="sep" />
          <div>
            <div className="label-xs" style={{ marginBottom: 5 }}>Chains</div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {chains.map((c) => {
                const hidden = settings.hiddenChains.has(c.chain_id);
                const color = c.chain_type === 'protein' ? 'var(--accent-cyan)' : 'var(--accent-orange)';
                const bg = c.chain_type === 'protein' ? 'rgba(0,212,255,0.08)' : 'rgba(255,136,0,0.08)';
                return (
                  <button
                    key={c.chain_id}
                    onClick={() => onToggleChain(c.chain_id)}
                    title={`${c.chain_id}: ${c.chain_type}, ${c.n_residues} residues`}
                    style={{
                      display: 'flex', alignItems: 'center', gap: 4, padding: '3px 7px',
                      borderRadius: 4, border: `1px solid ${hidden ? 'var(--border-dim)' : color}`,
                      background: hidden ? 'transparent' : bg,
                      color: hidden ? 'var(--text-muted)' : color,
                      fontSize: 11, fontWeight: 700, cursor: 'pointer',
                      opacity: hidden ? 0.45 : 1, transition: 'all 0.12s',
                    }}
                  >
                    {hidden ? <EyeOff size={10} /> : <Eye size={10} />}
                    {c.chain_id}
                  </button>
                );
              })}
            </div>
          </div>
        </>
      )}

      <div className="sep" />

      {/* Overlays */}
      <div>
        <div className="label-xs" style={{ marginBottom: 5 }}>Overlays</div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
          <button
            onClick={onToggleHBonds}
            style={{
              background: settings.showHBonds ? 'rgba(0,255,136,0.1)' : 'transparent',
              border: `1px solid ${settings.showHBonds ? 'var(--accent-green)' : 'var(--border-dim)'}`,
              borderRadius: 4, padding: '4px 8px', fontSize: 11, cursor: 'pointer',
              color: settings.showHBonds ? 'var(--accent-green)' : 'var(--text-muted)',
              textAlign: 'left', width: '100%',
            }}
          >
            H-bonds {settings.showHBonds ? '✓' : '○'}
          </button>
          <button
            onClick={onToggleContacts}
            style={{
              background: settings.showContacts ? 'rgba(153,102,255,0.1)' : 'transparent',
              border: `1px solid ${settings.showContacts ? 'var(--accent-violet)' : 'var(--border-dim)'}`,
              borderRadius: 4, padding: '4px 8px', fontSize: 11, cursor: 'pointer',
              color: settings.showContacts ? 'var(--accent-violet)' : 'var(--text-muted)',
              textAlign: 'left', width: '100%',
            }}
          >
            Interface contacts {settings.showContacts ? '✓' : '○'}
          </button>
        </div>
      </div>

      {/* Legend */}
      <div className="sep" />
      <div>
        <div className="label-xs" style={{ marginBottom: 5 }}>Legend</div>
        {[
          { color: 'var(--accent-cyan)', label: 'Protein (primary)' },
          { color: 'var(--accent-violet)', label: 'Protein (alt chain)' },
          { color: 'var(--accent-orange)', label: 'DNA strand' },
          { color: 'var(--accent-yellow)', label: 'DNA (alt strand)' },
          { color: 'var(--accent-red)', label: 'Mutation site' },
        ].map(({ color, label }) => (
          <div key={label} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 3 }}>
            <div style={{ width: 8, height: 8, borderRadius: '50%', background: color, flexShrink: 0 }} />
            <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>{label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
