import { useState, useEffect } from 'react';
import type { LocationPoint } from '../../types';
import './ControlPanel.css';

interface ControlPanelProps {
  point: LocationPoint | null;
  startDate: string;
  endDate: string;
  onStartDateChange: (v: string) => void;
  onEndDateChange: (v: string) => void;
  onPointChange: (p: LocationPoint) => void;
  onSearch: () => void;
  loading: boolean;
}

export function ControlPanel({
  point,
  startDate,
  endDate,
  onStartDateChange,
  onEndDateChange,
  onPointChange,
  onSearch,
  loading,
}: ControlPanelProps) {
  const [lonInput, setLonInput] = useState(point ? String(point.lon) : '');
  const [latInput, setLatInput] = useState(point ? String(point.lat) : '');
  const [stage, setStage] = useState(0);

  // Rotate search stage hints while the request is in flight.
  useEffect(() => {
    if (!loading) { setStage(0); return; }
    const timer = setInterval(() => setStage((s) => (s + 1) % 3), 5000);
    return () => clearInterval(timer);
  }, [loading]);

  useEffect(() => {
    setLonInput(point ? String(point.lon) : '');
    setLatInput(point ? String(point.lat) : '');
  }, [point]);

  const applyCoords = () => {
    const lon = parseFloat(lonInput);
    const lat = parseFloat(latInput);
    if (!Number.isNaN(lon) && !Number.isNaN(lat)) {
      onPointChange({ lon, lat });
    }
  };

  const dateRangeInvalid = startDate && endDate && startDate > endDate;

  return (
    <div className="control-panel">
      <section className="control-panel__section">
        <h2 className="control-panel__title">Point coordinates</h2>
        <p className="control-panel__hint">
          Select a point on the map or enter longitude and latitude. The service creates a patch around this point.
        </p>
        <div className="control-panel__coords">
          <label className="control-panel__field">
            <span>Longitude</span>
            <input
              type="number"
              step="0.000001"
              placeholder="69.240"
              value={lonInput}
              onChange={(e) => setLonInput(e.target.value)}
              onBlur={applyCoords}
              onKeyDown={(e) => e.key === 'Enter' && applyCoords()}
            />
          </label>
          <label className="control-panel__field">
            <span>Latitude</span>
            <input
              type="number"
              step="0.000001"
              placeholder="40.450"
              value={latInput}
              onChange={(e) => setLatInput(e.target.value)}
              onBlur={applyCoords}
              onKeyDown={(e) => e.key === 'Enter' && applyCoords()}
            />
          </label>
        </div>
      </section>

      <section className="control-panel__section">
        <h2 className="control-panel__title">Sentinel-2 date range</h2>
        <div className="control-panel__dates">
          <label className="control-panel__field">
            <span>Start date</span>
            <input
              type="date"
              value={startDate}
              onChange={(e) => onStartDateChange(e.target.value)}
            />
          </label>
          <label className="control-panel__field">
            <span>End date</span>
            <input
              type="date"
              value={endDate}
              onChange={(e) => onEndDateChange(e.target.value)}
            />
          </label>
        </div>
        {dateRangeInvalid && (
          <p className="control-panel__error">The start date must not be after the end date.</p>
        )}
      </section>

      <button
        className="control-panel__submit"
        onClick={onSearch}
        disabled={!point || loading || Boolean(dateRangeInvalid)}
      >
        {loading
          ? 'Searching…'
          : point
            ? 'Find cloudy satellite images'
            : 'Select a point on the map first'}
      </button>
      {loading && (
        <ol className="control-panel__stages" aria-live="polite">
          {['Connecting to Earth Engine', 'Querying Sentinel-2 acquisitions', 'Ranking by cloud coverage'].map(
            (label, i) => (
              <li key={label} className={i <= stage ? 'is-active' : ''}>{label}</li>
            ),
          )}
        </ol>
      )}
    </div>
  );
}
