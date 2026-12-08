import { useState, useEffect, useMemo, useRef } from 'react';
import { Header } from '../components/Header/Header';
import type { Step } from '../components/Header/Header';
import { MapView } from '../components/MapView/MapView';
import { ControlPanel } from '../components/ControlPanel/ControlPanel';
import { UploadPanel } from '../components/UploadPanel/UploadPanel';
import { DateSelector } from '../components/DateSelector/DateSelector';
import { ResultComparison } from '../components/ResultComparison/ResultComparison';
import { NdviPanel } from '../components/NdviPanel/NdviPanel';
import { searchCloudyImages, analyzeImage, analyzeUpload, getBackendStatus, fetchNdviSeries, ApiError } from '../api/client';
import type { LocationPoint, CandidateImage, AnalysisResult, BackendStatus, NdviPoint } from '../types';
import { addDays, todayStr, monthsAgoStr } from '../utils/date';
import './Dashboard.css';

interface DashboardProps {
  onHome: () => void;
}

export function Dashboard({ onHome }: DashboardProps) {
  const [inputMode, setInputMode] = useState<'location' | 'upload'>('location');
  const [point, setPoint] = useState<LocationPoint | null>(null);
  const [startDate, setStartDate] = useState(monthsAgoStr(6));
  const [endDate, setEndDate] = useState(todayStr());
  const [status, setStatus] = useState<BackendStatus | null>(null);

  const [ndviPoints, setNdviPoints] = useState<NdviPoint[]>([]);
  const [ndviMode, setNdviMode] = useState('demo_baseline');
  const [ndviLoading, setNdviLoading] = useState(false);
  const [ndviError, setNdviError] = useState<string | null>(null);

  useEffect(() => {
    getBackendStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  const [candidates, setCandidates] = useState<CandidateImage[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);

  const [selectedCandidate, setSelectedCandidate] = useState<CandidateImage | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [analyzeLoading, setAnalyzeLoading] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);

  const step: Step = useMemo(() => {
    if (result || analyzeLoading || analyzeError) return 'result';
    if (hasSearched) return 'select';
    return 'locate';
  }, [result, analyzeLoading, analyzeError, hasSearched]);

  const handleSearch = async () => {
    if (!point) return;
    setSearchLoading(true);
    setSearchError(null);
    setSelectedCandidate(null);
    setResult(null);
    setAnalyzeError(null);
    try {
      const res = await searchCloudyImages({ ...point, start_date: startDate, end_date: endDate });
      setCandidates(res.candidates);
      setHasSearched(true);
    } catch (err) {
      setSearchError(err instanceof ApiError ? err.message : 'Search failed');
    } finally {
      setSearchLoading(false);
    }
  };

  // Selecting a date only highlights it; the analysis runs on an explicit action
  // (heavy: ~30 s of GEE downloads + model inference per request).
  const handleSelectCandidate = (candidate: CandidateImage) => {
    setSelectedCandidate(candidate);
    setAnalyzeError(null);
  };

  const handleAnalyzeSelected = async () => {
    if (!point || !selectedCandidate) return;
    analyzeAbortRef.current?.abort();
    const controller = new AbortController();
    analyzeAbortRef.current = controller;
    setAnalyzeLoading(true);
    setAnalyzeError(null);
    setResult(null);
    try {
      // Restrict the query to the selected acquisition date.
      const res = await analyzeImage({
        ...point,
        start_date: selectedCandidate.date,
        end_date: addDays(selectedCandidate.date, 1),
      }, controller.signal);
      if (controller.signal.aborted) return;
      setResult(res);
    } catch (err) {
      if (controller.signal.aborted) return;
      setAnalyzeError(err instanceof ApiError ? err.message : 'Analysis failed');
    } finally {
      if (!controller.signal.aborted) setAnalyzeLoading(false);
    }
  };

  const handleUpload = async (files: { combined?: File; sar?: File; s2?: File }) => {
    setAnalyzeLoading(true);
    setAnalyzeError(null);
    setResult(null);
    try {
      setResult(await analyzeUpload(files));
    } catch (err) {
      setAnalyzeError(err instanceof ApiError ? err.message : 'Upload analysis failed');
    } finally {
      setAnalyzeLoading(false);
    }
  };

  const handleBuildNdvi = async () => {
    if (!point) return;
    setNdviLoading(true);
    setNdviError(null);
    try {
      const res = await fetchNdviSeries({ ...point, start_date: startDate, end_date: endDate });
      setNdviPoints(res.points);
      setNdviMode(res.model_mode);
    } catch (err) {
      setNdviError(err instanceof ApiError ? err.message : 'NDVI series failed');
    } finally {
      setNdviLoading(false);
    }
  };

  const switchMode = (mode: 'location' | 'upload') => {
    setInputMode(mode);
    setAnalyzeError(null);
  };

  return (
    <div className="dashboard">
      <Header activeStep={step} onHome={onHome} status={status} />
      <div className="dashboard__body">
        <aside className="dashboard__panel dashboard__panel--left">
          <div className="dashboard__mode-tabs" role="tablist" aria-label="Analysis input mode">
            <button className={inputMode === 'location' ? 'is-active' : ''} onClick={() => switchMode('location')}>Search by location</button>
            <button className={inputMode === 'upload' ? 'is-active' : ''} onClick={() => switchMode('upload')}>Upload my own data</button>
          </div>
          {inputMode === 'location' ? <>
            <ControlPanel
              point={point} startDate={startDate} endDate={endDate}
              onStartDateChange={setStartDate} onEndDateChange={setEndDate}
              onPointChange={setPoint} onSearch={handleSearch} loading={searchLoading}
            />
            {searchError && <p className="dashboard__inline-error">{searchError}</p>}
            <div className="dashboard__divider" />
            <DateSelector
              candidates={candidates}
              selectedId={selectedCandidate?.image_id ?? null}
              onSelect={handleSelectCandidate}
              onAnalyze={handleAnalyzeSelected}
              loading={searchLoading}
              hasSearched={hasSearched}
              analyzing={analyzeLoading}
            />
            <NdviPanel
              points={ndviPoints}
              modelMode={ndviMode}
              loading={ndviLoading}
              error={ndviError}
              onBuild={handleBuildNdvi}
              canBuild={Boolean(point) && !ndviLoading}
            />
          </> : <UploadPanel loading={analyzeLoading} error={analyzeError} onSubmit={handleUpload} />}
        </aside>

        <main className="dashboard__panel dashboard__panel--center">
          <MapView point={point} onPick={setPoint} />
        </main>

        <aside className="dashboard__panel dashboard__panel--right">
          <ResultComparison result={result} loading={analyzeLoading} error={inputMode === 'location' ? analyzeError : null} />
        </aside>
      </div>
    </div>
  );
}
