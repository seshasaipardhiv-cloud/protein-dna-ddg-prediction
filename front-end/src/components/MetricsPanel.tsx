/**
 * MetricsPanel.tsx — Canonical Benchmark Performance & Model Registry
 *
 * Implements:
 *  - Pure black & lime design system (zero blue)
 *  - Canonical 5-Fold Grouped CV results (N=303 WT-Complex HeldOut)
 *  - Gauges & bars in electric lime (#D7FF3F) & warm amber (#FFB800)
 *  - Model artifact availability verification
 */

import { useEffect, useState } from 'react';
import { BarChart2, ChevronDown, ChevronRight, CheckCircle2, XCircle } from 'lucide-react';
import { api } from '../api/client';
import type { ModelStatusResult } from '../types/api';

interface BenchmarkRow {
  Regime: string;
  Category: string;
  Target: string;
  Unit: string;
  Best_Model: string;
  Best_MAE: number;
  Best_R2: number;
  Best_Pearson_r: number;
  AUROC: number | null;
  N_Eval: number;
}

function ScientificMetricBar({ mae, baseline, unit }: { mae: number; baseline: number; unit: string }) {
  const pct = Math.min(100, Math.max(12, (mae / (baseline || 1)) * 100));
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 3 }}>
      <div
        style={{
          flex: 1,
          height: 3,
          background: 'var(--border-dim)',
          borderRadius: 'var(--radius-xs)',
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            width: `${pct}%`,
            height: '100%',
            background: 'var(--accent-lime)',
            borderRadius: 'var(--radius-xs)',
          }}
        />
      </div>
      <span
        style={{
          fontSize: 10,
          fontFamily: 'var(--font-mono)',
          color: 'var(--text-primary)',
          minWidth: 55,
          textAlign: 'right',
        }}
      >
        {mae.toFixed(3)} {unit}
      </span>
    </div>
  );
}

export default function MetricsPanel() {
  const [rows, setRows] = useState<BenchmarkRow[]>([]);
  const [status, setStatus] = useState<ModelStatusResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedCats, setExpandedCats] = useState<Set<string>>(
    new Set(['1. Delta Contacts', '4. Local Displacement'])
  );

  useEffect(() => {
    Promise.all([
      api.getBenchmarkSummary().then((d) => setRows(d.rows as unknown as BenchmarkRow[])),
      api.getModelStatus().then(setStatus),
    ])
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: 24, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8 }}>
        <span className="spinner-lime" />
        <span className="label-micro">Mounting Benchmark Registry…</span>
      </div>
    );
  }

  if (error) {
    return (
      <div
        style={{
          background: 'var(--accent-red-dim)',
          border: '1px solid var(--border-red)',
          padding: '8px 10px',
          borderRadius: 'var(--radius-xs)',
          fontSize: 11,
          color: 'var(--accent-red)',
          fontFamily: 'var(--font-mono)',
        }}
      >
        {error}
      </div>
    );
  }

  const byCategory: Record<string, BenchmarkRow[]> = {};
  for (const row of rows) {
    if (!byCategory[row.Category]) byCategory[row.Category] = [];
    byCategory[row.Category].push(row);
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* ── Active Artifact Registry ── */}
      {status && (
        <div>
          <div className="label-micro" style={{ marginBottom: 6 }}>Model Artifact Status</div>
          <div
            style={{
              background: 'var(--bg-panel-elevated)',
              border: '1px solid var(--border-dim)',
              borderRadius: 'var(--radius-xs)',
              padding: '8px 10px',
              display: 'flex',
              flexDirection: 'column',
              gap: 4,
            }}
          >
            {Object.entries(status.artifacts).map(([name, info]) => (
              <div
                key={name}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  fontSize: 10,
                  fontFamily: 'var(--font-mono)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  {info.available ? (
                    <CheckCircle2 size={11} style={{ color: 'var(--accent-lime)' }} />
                  ) : (
                    <XCircle size={11} style={{ color: 'var(--accent-red)' }} />
                  )}
                  <span style={{ color: info.available ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                    {name.replace(/_/g, ' ')}
                  </span>
                </div>
                <span className={`badge-tech ${info.available ? 'badge-lime' : 'badge-neutral'}`} style={{ fontSize: 8 }}>
                  {info.available ? (info.n_pairs ? `N=${info.n_pairs}` : 'MOUNTED') : 'OFFLINE'}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Canonical Benchmark Summary ── */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
          <div className="label-micro" style={{ color: 'var(--accent-lime)' }}>
            Canonical Held-Out CV (N=303)
          </div>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
            <button
              className="btn btn-ghost"
              style={{ fontSize: 9, padding: '2px 6px' }}
              onClick={() => {
                const all = new Set(Object.keys(byCategory));
                if (expandedCats.size === all.size) {
                  setExpandedCats(new Set());
                } else {
                  setExpandedCats(all);
                }
              }}
            >
              {expandedCats.size === Object.keys(byCategory).length ? 'COLLAPSE ALL' : 'EXPAND ALL'}
            </button>
            <span className="badge-tech badge-neutral">5-FOLD GROUPED</span>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {Object.entries(byCategory).map(([cat, catRows]) => {
            const isExpanded = expandedCats.has(cat);
            return (
              <div
                key={cat}
                style={{
                  background: 'var(--bg-panel-elevated)',
                  border: '1px solid var(--border-dim)',
                  borderRadius: 'var(--radius-xs)',
                  overflow: 'hidden',
                }}
              >
                <button
                  onClick={() => {
                    const next = new Set(expandedCats);
                    isExpanded ? next.delete(cat) : next.add(cat);
                    setExpandedCats(next);
                  }}
                  style={{
                    background: 'transparent',
                    border: 'none',
                    width: '100%',
                    padding: '8px 10px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    cursor: 'pointer',
                    color: 'var(--text-primary)',
                    fontFamily: 'var(--font-mono)',
                    fontSize: 10,
                    fontWeight: 700,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                    {isExpanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
                    <span>{cat}</span>
                  </div>
                  <span style={{ fontSize: 9, color: 'var(--text-muted)' }}>{catRows.length} targets</span>
                </button>

                {isExpanded && (
                  <div style={{ padding: '4px 10px 10px', borderTop: '1px solid var(--border-hairline)' }}>
                    {catRows.map((row) => (
                      <div key={row.Target} style={{ marginBottom: 6, paddingTop: 4 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10 }}>
                          <span style={{ color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
                            {row.Target.replace(/_/g, ' ')}
                          </span>
                          <span style={{ color: 'var(--accent-amber)', fontSize: 9, fontFamily: 'var(--font-mono)' }}>
                            {row.Best_Model.replace(/_/g, ' ')}
                          </span>
                        </div>

                        {row.AUROC != null ? (
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 3 }}>
                            <div style={{ flex: 1, height: 3, background: 'var(--border-dim)', borderRadius: 2 }}>
                              <div
                                style={{
                                  width: `${Math.min(100, row.AUROC * 100)}%`,
                                  height: '100%',
                                  background: 'var(--accent-lime)',
                                  borderRadius: 2,
                                }}
                              />
                            </div>
                            <span style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--accent-lime)' }}>
                              AUROC {row.AUROC.toFixed(3)}
                            </span>
                          </div>
                        ) : (
                          <ScientificMetricBar mae={row.Best_MAE} baseline={row.Best_MAE * 1.5} unit={row.Unit} />
                        )}

                        {row.Best_R2 != null && row.Best_R2 > 0 && (
                          <div style={{ fontSize: 9, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>
                            R² = {row.Best_R2.toFixed(3)} · r = {row.Best_Pearson_r?.toFixed(3)} · N={row.N_Eval}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div
        style={{
          padding: '8px',
          background: 'var(--bg-pure)',
          border: '1px solid var(--border-dim)',
          borderRadius: 'var(--radius-xs)',
          fontSize: 9,
          color: 'var(--text-muted)',
          fontFamily: 'var(--font-mono)',
          lineHeight: 1.4,
        }}
      >
        Metrics sourced directly from <code>results/structural/canonical_model_comparison_table.csv</code>.
        Reflects grouped 5-fold cross-validation on 303 experimental complexes.
      </div>
    </div>
  );
}
