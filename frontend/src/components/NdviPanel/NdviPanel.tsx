import { useMemo } from 'react';
import type { NdviPoint } from '../../types';
import './NdviPanel.css';

interface NdviPanelProps {
  points: NdviPoint[];
  modelMode: string;
  loading: boolean;
  error: string | null;
  onBuild: () => void;
  canBuild: boolean;
}

const W = 1040;
const H = 380;
const M = { top: 28, right: 20, bottom: 46, left: 52 };

function pointColor(p: NdviPoint): string {
  if (p.source.startsWith('reconstructed_neural')) return '#a78bfa';
  if (p.source.startsWith('reconstructed_demo')) return '#22b8cf';
  if (p.source === 'observed') return '#3ecf72';
  return '#9ca3af';
}

function sourceLabel(p: NdviPoint): string {
  if (p.source === 'observed') return 'observed';
  if (p.source.startsWith('reconstructed_neural')) return 'reconstructed (neural)';
  if (p.source.startsWith('reconstructed_demo')) return 'reconstructed (baseline)';
  if (p.source === 'cloudy_skipped') return 'cloudy — skipped';
  return p.source;
}

export function NdviPanel({ points, modelMode, loading, error, onBuild, canBuild }: NdviPanelProps) {
  const chart = useMemo(() => {
    const withNdvi = points.filter((p) => p.ndvi !== null);
    if (withNdvi.length === 0) return null;
    const values = withNdvi.map((p) => p.ndvi as number);
    const yMin = Math.min(0, Math.floor(Math.min(...values) * 10) / 10 - 0.05);
    const yMax = Math.max(0.4, Math.ceil(Math.max(...values) * 10) / 10 + 0.05);
    const innerW = W - M.left - M.right;
    const innerH = H - M.top - M.bottom;
    const time = (date: string) => new Date(date).getTime();
    const t0 = time(points[0].date);
    const span = Math.max(1, time(points[points.length - 1].date) - t0);
    const x = (date: string) => M.left + ((time(date) - t0) / span) * innerW;
    const y = (v: number) => M.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH;
    // One unbroken season curve; a link that touches a reconstructed date takes its colour.
    const segments = withNdvi.slice(1).map((p, i) => {
      const prev = withNdvi[i];
      return {
        d: `M ${x(prev.date)} ${y(prev.ndvi as number)} L ${x(p.date)} ${y(p.ndvi as number)}`,
        color: pointColor(prev.source === 'observed' ? p : prev),
      };
    });
    const xTicks = Array.from({ length: 8 }, (_, i) => new Date(t0 + (span * i) / 7).toISOString().slice(0, 10));
    const yTicks = [yMin, (yMin + yMax) / 2, yMax];
    return { x, y, segments, xTicks, yTicks };
  }, [points]);

  const downloadCsv = () => {
    const header = 'date,ndvi,cloud_percent,source,s1_date';
    const rows = points.map((p) =>
      [p.date, p.ndvi ?? '', p.cloud_percent, p.source, p.s1_date ?? ''].join(','),
    );
    const blob = new Blob([header + '\n' + rows.join('\n')], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'ndvi_series.csv';
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <section className="ndvi-panel">
      <div className="ndvi-panel__head">
        <h3 title="NDVI — Normalized Difference Vegetation Index, a standard measure of plant health">
          Vegetation index (NDVI) season curve
        </h3>
        <p className="ndvi-panel__hint">
          Observed NDVI for clear acquisitions; cloudy dates are filled by the{' '}
          {modelMode === 'neural' ? 'fine-tuned neural model' : 'demo baseline'} — exactly the
          gap-free crop-monitoring use case.
        </p>
      </div>

      {points.length > 0 && (
        <button className="ndvi-panel__csv" type="button" onClick={downloadCsv}>
          Export CSV
        </button>
      )}

      {loading && (
        <div className="ndvi-panel__status">
          Building NDVI series — reconstructing up to 4 cloudy dates, this takes about 30 seconds…
        </div>
      )}
      {error && <div className="ndvi-panel__status ndvi-panel__status--error">{error}</div>}

      {!loading && !error && points.length === 0 && (
        <button className="ndvi-panel__build" type="button" onClick={onBuild} disabled={!canBuild}>
          Build season curve (~30 s)
        </button>
      )}

      {chart && (
        <svg className="ndvi-panel__chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="NDVI time series chart">
          {chart.yTicks.map((t) => (
            <g key={t}>
              <line x1={M.left} x2={W - M.right} y1={chart.y(t)} y2={chart.y(t)} stroke="var(--border)" strokeWidth="1" />
              <text x={M.left - 8} y={chart.y(t) + 4} textAnchor="end" fontSize="12" fill="var(--text-tertiary)" fontFamily="var(--font-mono)">
                {t.toFixed(2)}
              </text>
            </g>
          ))}
          {/* cloud coverage bars */}
          {points.map((p, i) => {
            const h = (Math.min(100, p.cloud_percent) / 100) * 110;
            return (
              <rect
                key={'c' + i}
                x={chart.x(p.date) - 5}
                y={H - M.bottom - h}
                width={10}
                height={h}
                fill="var(--surface-elevated)"
                opacity="0.7"
              />
            );
          })}
          {chart.segments.map((s, i) => (
            <path key={'s' + i} d={s.d} fill="none" stroke={s.color} strokeWidth="3" strokeLinecap="round" />
          ))}
          {points.map((p, i) => (
            <g key={'p' + i}>
              {p.ndvi !== null && (
                <circle cx={chart.x(p.date)} cy={chart.y(p.ndvi)} r={5} fill={pointColor(p)} stroke="var(--bg-elevated)" strokeWidth="2">
                  <title>{`${p.date} · NDVI ${p.ndvi} · ${sourceLabel(p)} · cloud ${p.cloud_percent}%`}</title>
                </circle>
              )}
            </g>
          ))}
          {chart.xTicks.map((date) => (
            <text key={date} x={chart.x(date)} y={H - M.bottom + 18} textAnchor="middle" fontSize="12" fill="var(--text-tertiary)" fontFamily="var(--font-mono)">
              {date.slice(5)}
            </text>
          ))}
          <text x={M.left + 4} y={M.top - 10} fontSize="12" fill="var(--text-tertiary)">
            grey bars = cloud coverage · green = observed · purple = neural reconstruction · teal = baseline
          </text>
        </svg>
      )}

      {points.length > 0 && (() => {
        const withNdvi = points.filter((p) => p.ndvi !== null);
        const vals = withNdvi.map((p) => p.ndvi as number);
        const obs = withNdvi.filter((p) => p.source === 'observed').length;
        const rec = withNdvi.filter((p) => p.source.startsWith('reconstructed')).length;
        return (
          <div className="ndvi-panel__stats">
            <span><strong>{withNdvi.length}</strong> NDVI points</span>
            <span><strong>{obs}</strong> observed</span>
            <span><strong>{rec}</strong> reconstructed</span>
            <span><strong>{Math.min(...vals).toFixed(2)}–{Math.max(...vals).toFixed(2)}</strong> range</span>
          </div>
        );
      })()}

      {points.length > 0 && (
        <details className="ndvi-panel__details">
          <summary>Per-date table ({points.length})</summary>
          <ul className="ndvi-panel__legend">
            {points.map((p) => (
              <li key={p.date} title={p.error || sourceLabel(p)}>
                <span className="ndvi-panel__dot" style={{ background: pointColor(p) }} />
                <strong>{p.date}</strong>
                <span>{p.ndvi !== null ? `NDVI ${p.ndvi}` : sourceLabel(p)}</span>
                <span className="ndvi-panel__legend-cloud">{p.cloud_percent}%</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
