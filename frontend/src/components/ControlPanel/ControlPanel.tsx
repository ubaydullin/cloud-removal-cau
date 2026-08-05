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
        <h2 className="control-panel__title">Coordinates</h2>
        <p className="control-panel__hint">Click the map or enter coordinates manually</p>
        <div className="control-panel__coords">
          <label className="control-panel__field">
            <span>Lon</span>
            <input
              type="number"
              step="0.000001"
              value={lonInput}
              onChange={(e) => setLonInput(e.target.value)}
              onBlur={applyCoords}
              placeholder="69.240"
            />
          </label>
          <label className="control-panel__field">
            <span>Lat</span>
            <input
              type="number"
              step="0.000001"
              value={latInput}
              onChange={(e) => setLatInput(e.target.value)}
              onBlur={applyCoords}
              placeholder="41.300"
            />
          </label>
        </div>
      </section>

      <section className="control-panel__section">
        <h2 className="control-panel__title">Date Range</h2>
        <div className="control-panel__dates">
          <label className="control-panel__field">
            <span>Start Date</span>
            <input
              type="date"
              value={startDate}
              onChange={(e) => onStartDateChange(e.target.value)}
            />
          </label>
          <label className="control-panel__field">
            <span>End Date</span>
            <input
              type="date"
              value={endDate}
              onChange={(e) => onEndDateChange(e.target.value)}
            />
          </label>
        </div>
        {dateRangeInvalid && (
          <p className="control-panel__error">Start date cannot be later than end date</p>
        )}
      </section>

      <button
        className="control-panel__submit"
        onClick={onSearch}
        disabled={!point || loading || Boolean(dateRangeInvalid)}
      >
        {loading ? 'Searching…' : 'Find Cloudy Images'}
      </button>
    </div>
  );
}
