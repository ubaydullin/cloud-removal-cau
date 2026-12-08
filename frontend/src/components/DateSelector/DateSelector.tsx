import type { CandidateImage } from '../../types';
import { cloudSeverity } from '../../types';
import './DateSelector.css';

interface DateSelectorProps {
  candidates: CandidateImage[];
  selectedId: string | null;
  onSelect: (candidate: CandidateImage) => void;
  onAnalyze: (candidate: CandidateImage) => void;
  loading: boolean;
  hasSearched: boolean;
  analyzing: boolean;
}

function ThumbnailPlaceholder() {
  return (
    <div className="date-card__thumb date-card__thumb--placeholder">
      <span>Preview unavailable</span>
    </div>
  );
}

export function DateSelector({ candidates, selectedId, onSelect, onAnalyze, loading, hasSearched, analyzing }: DateSelectorProps) {
  if (loading) {
    return (
      <div className="date-selector date-selector--empty">
        <span className="date-selector__scan" />
        <p>Searching Sentinel-2 imagery…</p>
      </div>
    );
  }

  if (candidates.length === 0) {
    return (
      <div className="date-selector date-selector--empty">
        <p>
          {hasSearched
            ? 'No Sentinel-2 acquisitions found for this point and range. Try widening the date range or moving the point.'
            : 'Select a point and date range to search Sentinel-2 imagery.'}
        </p>
      </div>
    );
  }

  const selected = candidates.find((c) => c.image_id === selectedId) ?? null;

  return (
    <div className="date-selector">
      <p className="date-selector__count">
        {candidates.length} Sentinel-2 image{candidates.length === 1 ? '' : 's'} found · sorted by patch cloud coverage
      </p>
      <div className="date-selector__grid">
        {candidates.map((c) => {
          const severity = cloudSeverity(c.cloud_percent);
          const active = c.image_id === selectedId;
          return (
            <button
              key={c.image_id}
              className={'date-card' + (active ? ' is-selected' : '')}
              onClick={() => onSelect(c)}
              aria-pressed={active}
            >
              {c.thumbnail_url ? (
                <img className="date-card__thumb" src={c.thumbnail_url} alt={`Sentinel-2 preview from ${c.date}`} loading="lazy" />
              ) : (
                <ThumbnailPlaceholder />
              )}
              <div className="date-card__meta">
                <span className="date-card__date">{c.date}</span>
                <span className={`date-card__badge date-card__badge--${severity}`}>
                  {c.cloud_percent.toFixed(1)}% cloud cover
                </span>
              </div>
            </button>
          );
        })}
      </div>
      <button
        className="date-selector__analyze"
        type="button"
        disabled={!selected || analyzing}
        onClick={() => selected && onAnalyze(selected)}
      >
        {analyzing
          ? 'Running inference…'
          : selected
            ? `Analyze ${selected.date} →`
            : 'Select a date above, then analyze'}
      </button>
    </div>
  );
}
