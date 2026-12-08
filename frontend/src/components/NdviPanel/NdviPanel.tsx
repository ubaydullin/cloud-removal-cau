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

const W = 640;
const H = 260;
const M = { top: 24, right: 16, bottom: 42, left: 44 };

function pointColor(p: NdviPoint): string {
  if (p.source.startsWith('reconstructed_neural')) return '#7c3aed';
  if (p.source.startsWith('reconstructed_demo')) return '#0e7490';
  if (p.source === 'observed') return '#15803d';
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
    const x = (i: number) => M.left + (i / Math.max(1, points.length - 1)) * innerW;
    const y = (v: number) => M.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH;
    const segments: { d: string; color: string }[] = [];
    let current: { d: string; color: string } | null = null;
    points.forEach((p, i) => {
      if (p.ndvi === null) {
        if (current) segments.push(current);
        current = null;
        return;
      }
      const color = pointColor(p);
      if (!current || current.color !== color) {
        if (current) segments.push(current);
        current = { d: `M ${x(i)} ${y(p.ndvi)}`, color };
      } else {
        current.d += ` L ${x(i)} ${y(p.ndvi)}`;
      }
    });
    if (current) segments.push(current);
    const yTicks = [yMin, (yMin + yMax) / 2, yMax];
    return { points, x, y, segments, yTicks, withNdvi };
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
          Building NDVI series — reconstructing up to 4 cloudy dates, this takes 1–3 minutes…
        </div>
      )}
      {error && <div className="ndvi-panel__status ndvi-panel__status--error">{error}</div>}

      {!loading && !error && points.length === 0 && (
        <button className="ndvi-panel__build" type="button" onClick={onBuild} disabled={!canBuild}>
          Build season curve (~1–3 min)
        </button>
      )}

      {chart && (
        <svg className="ndvi-panel__chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="NDVI time series chart">
          {chart.yTicks.map((t) => (
            <g key={t}>
              <line x1={M.left} x2={W - M.right} y1={chart.y(t)} y2={chart.y(t)} stroke="#e2e8f0" strokeWidth="1" />
              <text x={M.left - 6} y={chart.y(t) + 4} textAnchor="end" fontSize="11" fill="#64748b">
                {t.toFixed(2)}
              </text>
            </g>
          ))}
          {/* cloud coverage bars */}
          {points.map((p, i) => {
            const h = (Math.min(100, p.cloud_percent) / 100) * 70;
            return (
              <rect
                key={'c' + i}
                x={chart.x(i) - 5}
                y={H - M.bottom - h}
                width={10}
                height={h}
                fill="#cbd5e1"
                opacity="0.45"
              />
            );
          })}
          {chart.segments.map((s, i) => (
            <path key={'s' + i} d={s.d} fill="none" stroke={s.color} strokeWidth="2.5" strokeLinecap="round" />
          ))}
          {points.map((p, i) => (
            <g key={'p' + i}>
              {p.ndvi !== null && (
                <circle cx={chart.x(i)} cy={chart.y(p.ndvi)} r={4} fill={pointColor(p)} stroke="#fff" strokeWidth="1.5">
                  <title>{`${p.date} · NDVI ${p.ndvi} · ${sourceLabel(p)} · cloud ${p.cloud_percent}%`}</title>
                </circle>
              )}
              {i % Math.ceil(points.length / 8) === 0 && (
                <text x={chart.x(i)} y={H - M.bottom + 16} textAnchor="middle" fontSize="10.5" fill="#64748b">
                  {p.date.slice(5)}
                </text>
              )}
            </g>
          ))}
          <text x={M.left + 4} y={M.top - 8} fontSize="11" fill="#64748b">
            grey bars = cloud coverage · green = observed · purple = neural · teal = baseline
          </text>
        </svg>
      )}

      {points.length > 0 && (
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
      )}
    </section>
  );
}
