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
import type { LocationPoint, CandidateImage, AnalysisResult, BackendStatus, NdviPoint, UploadFiles } from '../types';
import { addDays, todayStr, monthsAgoStr } from '../utils/date';
import './Dashboard.css';

interface DashboardProps {
  onHome: () => void;
}

// The Sardoba dam failed on 1 May 2020; on 9 May the satellite saw only cloud.
const FLOOD_EXAMPLE = { point: { lon: 68.54, lat: 40.51 }, start: '2020-04-20', end: '2020-06-10', date: '2020-05-09' };

// The analysis is restricted to the selected acquisition date.
const dayQuery = (point: LocationPoint, candidate: CandidateImage) =>
  ({ ...point, start_date: candidate.date, end_date: addDays(candidate.date, 1) });

export function Dashboard({ onHome }: DashboardProps) {
  const [inputMode, setInputMode] = useState<'location' | 'upload'>('location');
  const [point, setPoint] = useState<LocationPoint | null>(null);
  const [startDate, setStartDate] = useState(monthsAgoStr(6));
  const [endDate, setEndDate] = useState(todayStr());
  const [status, setStatus] = useState<BackendStatus | null>(null);

  const [candidates, setCandidates] = useState<CandidateImage[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);

  const [selectedCandidate, setSelectedCandidate] = useState<CandidateImage | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [analyzeLoading, setAnalyzeLoading] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);

  const [ndviPoints, setNdviPoints] = useState<NdviPoint[]>([]);
  const [ndviMode, setNdviMode] = useState('demo_baseline');
  const [ndviLoading, setNdviLoading] = useState(false);
  const [ndviError, setNdviError] = useState<string | null>(null);
  const ndviRequestRef = useRef(0);

  // Explicit navigation override: lets the user go back a stage without
  // discarding the collected state.
  const [stepOverride, setStepOverride] = useState<Step | null>(null);

  useEffect(() => {
    getBackendStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  const step: Step = useMemo(() => {
    if (stepOverride) return stepOverride;
    if (result || analyzeLoading || analyzeError) return 'result';
    if (hasSearched) return 'select';
    return 'locate';
  }, [stepOverride, result, analyzeLoading, analyzeError, hasSearched]);

  // Each step starts at its top, not where the previous one was scrolled to.
  useEffect(() => { window.scrollTo(0, 0); }, [step]);

  // Search while the user is still looking at the map.
  useEffect(() => {
    if (!point || !startDate || !endDate || startDate >= endDate) return;
    const timer = setTimeout(() => {
      searchCloudyImages({ ...point, start_date: startDate, end_date: endDate }).catch(() => {});
    }, 500);
    return () => clearTimeout(timer);
  }, [point, startDate, endDate]);

  const goTo = (s: Step) => setStepOverride(s);
  const clearOverride = () => setStepOverride(null);

  // A new region or a new result must never be overwritten by an older request.
  const cancelAnalysis = () => {
    analyzeAbortRef.current?.abort();
    setAnalyzeLoading(false);
  };

  const search = async (point: LocationPoint, startDate: string, endDate: string) => {
    cancelAnalysis();
    ndviRequestRef.current += 1;
    setNdviPoints([]);
    setNdviError(null);
    setNdviLoading(false);
    setSearchLoading(true);
    setSearchError(null);
    setSelectedCandidate(null);
    setResult(null);
    setAnalyzeError(null);
    clearOverride();
    try {
      const res = await searchCloudyImages({ ...point, start_date: startDate, end_date: endDate });
      setCandidates(res.candidates);
      setHasSearched(true);
      return res.candidates;
    } catch (err) {
      setSearchError(err instanceof ApiError ? err.message : 'Search failed');
    } finally {
      setSearchLoading(false);
    }
  };

  const handleFloodExample = async () => {
    const { point, start, end, date } = FLOOD_EXAMPLE;
    setPoint(point);
    setStartDate(start);
    setEndDate(end);
    const scene = (await search(point, start, end))?.find((c) => c.date === date);
    if (!scene) return;
    setPoint(point); // the map stays clickable during the search
    setSelectedCandidate(scene);
    await analyze(point, scene);
  };

  // Selecting a date highlights it and quietly starts the analysis: the button then picks it up.
  const handleSelectCandidate = (candidate: CandidateImage) => {
    setSelectedCandidate(candidate);
    setAnalyzeError(null);
    if (point) analyzeImage(dayQuery(point, candidate)).catch(() => {}); // shown if the user asks for it
  };

  const analyze = async (point: LocationPoint, candidate: CandidateImage) => {
    analyzeAbortRef.current?.abort();
    const controller = new AbortController();
    analyzeAbortRef.current = controller;
    setAnalyzeLoading(true);
    setAnalyzeError(null);
    setResult(null);
    clearOverride();
    try {
      const res = await analyzeImage(dayQuery(point, candidate));
      if (controller.signal.aborted) return;
      setResult(res);
    } catch (err) {
      if (controller.signal.aborted) return;
      setAnalyzeError(err instanceof ApiError ? err.message : 'Analysis failed');
    } finally {
      if (!controller.signal.aborted) setAnalyzeLoading(false);
    }
  };

  const handleUpload = async (files: UploadFiles) => {
    cancelAnalysis();
    setSelectedCandidate(null);
    setAnalyzeLoading(true);
    setAnalyzeError(null);
    setResult(null);
    clearOverride();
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
    const request = ++ndviRequestRef.current;
    setNdviLoading(true);
    setNdviError(null);
    try {
      const res = await fetchNdviSeries({ ...point, start_date: startDate, end_date: endDate });
      if (request !== ndviRequestRef.current) return;
      setNdviPoints(res.points);
      setNdviMode(res.model_mode);
    } catch (err) {
      if (request === ndviRequestRef.current) setNdviError(err instanceof ApiError ? err.message : 'NDVI series failed');
    } finally {
      if (request === ndviRequestRef.current) setNdviLoading(false);
    }
  };

  const switchMode = (mode: 'location' | 'upload') => {
    setInputMode(mode);
    setAnalyzeError(null);
  };

  const maxReached: Step = result || analyzeError ? 'result' : hasSearched ? 'select' : 'locate';

  return (
    <div className="dashboard">
      <Header activeStep={step} onHome={onHome} status={status} onStepClick={goTo} maxReached={maxReached} />
      <main key={step} className={`stage stage--${step} stage-fade`}>
        {step === 'locate' && (
          <section className="stage stage-locate">
            <div className="stage-locate__map">
              <MapView point={point} onPick={(p) => { setPoint(p); clearOverride(); }} />
            </div>
            <div className="stage-locate__panel">
              <div className="dashboard__panel">
                {inputMode === 'location' ? (
                  <>
                    <button className="flood-example" type="button" onClick={handleFloodExample} disabled={searchLoading}>
                      <strong>Show a flood example →</strong>
                      <span>Sardoba dam, 9 May 2020, 100% cloud</span>
                    </button>
                    <ControlPanel
                      point={point} startDate={startDate} endDate={endDate}
                      onStartDateChange={setStartDate} onEndDateChange={setEndDate}
                      onPointChange={setPoint} onSearch={() => point && search(point, startDate, endDate)} loading={searchLoading}
                    />
                    {searchError && <p className="dashboard__inline-error">{searchError}</p>}
                    <button
                      className="advanced-link"
                      type="button"
                      onClick={() => switchMode('upload')}
                      title="Offline demo mode: run the model on your own preprocessed rasters, no satellite connection needed"
                    >
                      Advanced: analyze custom raster files (.npy / GeoTIFF)
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      className="stage-back"
                      type="button"
                      onClick={() => switchMode('location')}
                      style={{ marginBottom: 12 }}
                    >
                      ← Back to satellite search
                    </button>
                    <UploadPanel loading={analyzeLoading} error={analyzeError} onSubmit={handleUpload} />
                  </>
                )}
              </div>
            </div>
            <p className="stage-locate__hint">
              {point
                ? `Point selected (${point.lat.toFixed(3)}, ${point.lon.toFixed(3)}) — set the season and search.`
                : 'Step 01 — click the map to place the analysis point, or enter coordinates.'}
            </p>
          </section>
        )}

        {step === 'select' && (
          <section className="stage stage-select">
            <div className="stage-select__head">
              <button className="stage-back" onClick={() => goTo('locate')}>← Step 01</button>
              <div>
                <h2 className="stage-title">Select a Sentinel-2 acquisition</h2>
                <p className="stage-subtitle">
                  {point ? `Region: ${point.lat.toFixed(3)}, ${point.lon.toFixed(3)} · ${startDate} … ${endDate}` : ''}
                </p>
              </div>
            </div>
            <div className="stage-select__body dashboard__panel">
              <DateSelector
                candidates={candidates}
                selectedId={selectedCandidate?.image_id ?? null}
                onSelect={handleSelectCandidate}
                onAnalyze={(candidate) => point && analyze(point, candidate)}
                loading={searchLoading}
                hasSearched={hasSearched}
                analyzing={analyzeLoading}
              />
              {analyzeError && <p className="dashboard__inline-error">{analyzeError}</p>}
            </div>
          </section>
        )}

        {step === 'result' && (
          <section className="stage stage-result">
            <div className="stage-result__head">
              <button className="stage-back" onClick={() => goTo(selectedCandidate ? 'select' : 'locate')}>← {selectedCandidate ? 'Step 02' : 'Back'}</button>
              <div>
                <h2 className="stage-title">Field report</h2>
                <p className="stage-subtitle">
                  {selectedCandidate
                    ? `Target date ${selectedCandidate.date} · ${selectedCandidate.cloud_percent.toFixed(1)}% cloud · reconstructed with the ${status?.model_mode === 'neural' ? 'neural model' : 'demo baseline'}`
                    : 'Uploaded data analysis'}
                </p>
              </div>
            </div>
            <div className="stage-result__stack">
              <div className="stage-result__comparison dashboard__panel">
                <ResultComparison result={result} loading={analyzeLoading} error={analyzeError} />
              </div>
              {selectedCandidate && <div className="stage-result__ndvi dashboard__panel">
                <NdviPanel
                  points={ndviPoints}
                  modelMode={ndviMode}
                  loading={ndviLoading}
                  error={ndviError}
                  onBuild={handleBuildNdvi}
                  canBuild={Boolean(point) && !ndviLoading}
                />
              </div>}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
