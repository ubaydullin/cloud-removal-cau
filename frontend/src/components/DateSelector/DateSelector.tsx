import type { CandidateImage } from '../../types';
import { cloudSeverity } from '../../types';
import './DateSelector.css';

interface DateSelectorProps {
  candidates: CandidateImage[];
  selectedId: string | null;
  onSelect: (candidate: CandidateImage) => void;
  loading: boolean;
}

function ThumbnailPlaceholder() {
  return (
    <div className="date-card__thumb date-card__thumb--placeholder">
      <span>Ko'rinish yo'q</span>
    </div>
  );
}

export function DateSelector({ candidates, selectedId, onSelect, loading }: DateSelectorProps) {
  if (loading) {
    return (
      <div className="date-selector date-selector--empty">
        <span className="date-selector__scan" />
        <p>GEE dan tasvirlar qidirilmoqda…</p>
      </div>
    );
  }

  if (candidates.length === 0) {
    return (
      <div className="date-selector date-selector--empty">
        <p>Hali natija yo'q. Hudud va sana oralig'ini tanlab qidiring.</p>
      </div>
    );
  }

  return (
    <div className="date-selector">
      <p className="date-selector__count">
        {candidates.length} ta tasvir topildi — bulut foizi bo'yicha saralangan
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
            >
              {c.thumbnail_url ? (
                <img className="date-card__thumb" src={c.thumbnail_url} alt={`${c.date} tasviri`} loading="lazy" />
              ) : (
                <ThumbnailPlaceholder />
              )}
              <div className="date-card__meta">
                <span className="date-card__date">{c.date}</span>
                <span className={`date-card__badge date-card__badge--${severity}`}>
                  {c.cloud_percent.toFixed(1)}% bulut
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
