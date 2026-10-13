/**
 * MetricsPanel.tsx — Canonical benchmark summary from real CSV results
 */

import { useEffect, useState } from 'react';
import { BarChart3, ChevronDown, ChevronRight } from 'lucide-react';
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

function MAEBar({ mae, baseline, unit }: { mae: number; baseline: number; unit: string }) {
  const pct = Math.min(100, (mae / baseline) * 100);
  const color = pct < 70 ? 'var(--accent-green)' : pct < 90 ? 'var(--accent-yellow)' : 'var(--accent-red)';
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
      <div style={{ flex: 1, height: 3, background: 'var(--border-dim)', borderRadius: 2, overflow: 'hidden' }}>
        <div style={{ width: `${pct}%`, height: '100%', background: color, borderRadius: 2 }} />
      </div>
      <span style={{ fontSize: 11, fontFamily: 'monospace', color: 'var(--text-secondary)', minWidth: 60, textAlign: 'right' }}>
        {mae.toFixed(3)} {unit}
      </span>
    </div>
  );
}

function ArtifactStatus({ status }: { status: ModelStatusResult }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
      {Object.entries(status.artifacts).map(([name, info]) => (
        <div key={name} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11 }}>
          <span style={{ color: info.available ? 'var(--accent-green)' : 'var(--accent-red)', fontSize: 10 }}>
            {info.available ? '●' : '○'}
          </span>
          <span style={{ color: info.available ? 'var(--text-secondary)' : 'var(--text-muted)', fontFamily: 'monospace', flex: 1 }}>
            {name}
          </span>
          {info.n_pairs && <span style={{ color: 'var(--text-muted)', fontSize: 10 }}>N={info.n_pairs}</span>}
        </div>
      ))}
    </div>
  );
}

export default function MetricsPanel() {
  const [rows, setRows] = useState<BenchmarkRow[]>([]);
  const [status, setStatus] = useState<ModelStatusResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedCats, setExpandedCats] = useState<Set<string>>(new Set(['1. Delta Contacts', '4. Local Displacement']));

  useEffect(() => {
    Promise.all([
      api.getBenchmarkSummary().then((d) => setRows(d.rows as unknown as BenchmarkRow[])),
      api.getModelStatus().then(setStatus),
    ]).catch((e) => setError(e.message)).finally(() => setLoading(false));
  }, []);

  if (loading) return <div style={{ textAlign: 'center', padding: 20 }}><span className="spinner" /></div>;
  if (error) return <div className="warn-box">{error}</div>;

  // Group by category
  const byCategory: Record<string, BenchmarkRow[]> = {};
  for (const row of rows) {
    if (!byCategory[row.Category]) byCategory[row.Category] = [];
    byCategory[row.Category].push(row);
  }

  return (
    <div>
      {/* Model artifact status */}
      {status && (
        <>
          <div className="section-title">Model Artifacts</div>
          <ArtifactStatus status={status} />
          <div className="sep" />
        </>
      )}

      {/* Benchmark results */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 10 }}>
        <BarChart3 size={13} style={{ color: 'var(--accent-cyan)' }} />
        <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)' }}>
          Canonical Benchmark — WT-Complex Held-Out CV (N=303)
        </span>
      </div>

      {Object.entries(byCategory).map(([cat, catRows]) => {
        const expanded = expandedCats.has(cat);
        return (
          <div key={cat} style={{ marginBottom: 6 }}>
            <button
              style={{ background: 'none', border: 'none', cursor: 'pointer', fontSize: 11,
                fontWeight: 600, color: 'var(--text-secondary)', display: 'flex', alignItems: 'center',
                gap: 5, width: '100%', textAlign: 'left', padding: '4px 0' }}
              onClick={() => {
                const next = new Set(expandedCats);
                expanded ? next.delete(cat) : next.add(cat);
                setExpandedCats(next);
              }}
            >
              {expanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
              {cat}
            </button>
            {expanded && (
              <div style={{ paddingLeft: 8 }}>
                {catRows.map((row) => (
                  <div key={row.Target} style={{ marginBottom: 8 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 3 }}>
                      <span style={{ fontSize: 11, color: 'var(--text-primary)', fontWeight: 500, flex: 1 }}>
                        {row.Target.replace(/_/g, ' ')}
                      </span>
                      <span style={{ fontSize: 10, color: 'var(--text-muted)', fontFamily: 'monospace' }}>
                        {row.Best_Model.replace(/_/g, ' ')}
                      </span>
                    </div>
                    {row.AUROC != null ? (
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>AUROC</span>
                        <div style={{ flex: 1, height: 3, background: 'var(--border-dim)', borderRadius: 2, overflow: 'hidden' }}>
                          <div style={{ width: `${(row.AUROC * 100).toFixed(0)}%`, height: '100%',
                            background: row.AUROC > 0.8 ? 'var(--accent-green)' : row.AUROC > 0.6 ? 'var(--accent-yellow)' : 'var(--accent-red)',
                            borderRadius: 2 }} />
                        </div>
                        <span style={{ fontSize: 11, fontFamily: 'monospace', color: 'var(--text-secondary)', minWidth: 40 }}>
                          {row.AUROC.toFixed(3)}
                        </span>
                      </div>
                    ) : (
                      <MAEBar mae={row.Best_MAE} baseline={row.Best_MAE * 1.5} unit={row.Unit} />
                    )}
                    {row.Best_R2 != null && row.Best_R2 > 0 && (
                      <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                        R² = {row.Best_R2.toFixed(3)} · r = {row.Best_Pearson_r?.toFixed(3)} · N={row.N_Eval}
                      </span>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        );
      })}

      <div className="info-box" style={{ marginTop: 10, fontSize: 10 }}>
        Metrics from <code>results/structural/canonical_model_comparison_table.csv</code>.
        WT-Complex HeldOut = 5-fold grouped cross-validation on N=303 experimental pairs.
        These are population-level statistics, not predictions for the current mutation.
      </div>
    </div>
  );
}
