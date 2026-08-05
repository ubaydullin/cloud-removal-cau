import { useState, useMemo } from 'react';
import { Header } from '../components/Header/Header';
import type { Step } from '../components/Header/Header';
import { MapView } from '../components/MapView/MapView';
import { ControlPanel } from '../components/ControlPanel/ControlPanel';
import { DateSelector } from '../components/DateSelector/DateSelector';
import { ResultComparison } from '../components/ResultComparison/ResultComparison';
import { searchCloudyImages, analyzeImage, ApiError } from '../api/client';
import type { LocationPoint, CandidateImage, AnalyzeResponse } from '../types';
import { addDays, todayStr, monthsAgoStr } from '../utils/date';
import './Dashboard.css';

export function Dashboard() {
  const [point, setPoint] = useState<LocationPoint | null>(null);
  const [startDate, setStartDate] = useState(monthsAgoStr(6));
  const [endDate, setEndDate] = useState(todayStr());

  const [candidates, setCandidates] = useState<CandidateImage[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);

  const [selectedCandidate, setSelectedCandidate] = useState<CandidateImage | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [analyzeLoading, setAnalyzeLoading] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);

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
      setSearchError(err instanceof ApiError ? err.message : 'Qidiruvda xato yuz berdi');
    } finally {
      setSearchLoading(false);
    }
  };

  const handleSelectCandidate = async (candidate: CandidateImage) => {
    if (!point) return;
    setSelectedCandidate(candidate);
    setAnalyzeLoading(true);
    setAnalyzeError(null);
    setResult(null);
    try {
      // Aynan shu sanadagi tasvirni olish uchun oralig'ni bitta kunga toraytiramiz —
      // backend har doim eng "bulutli" (yoki berilgan oraliqdagi birinchi) tasvirni oladi.
      const res = await analyzeImage({
        ...point,
        start_date: candidate.date,
        end_date: addDays(candidate.date, 1),
      });
      setResult(res);
    } catch (err) {
      setAnalyzeError(err instanceof ApiError ? err.message : 'Tahlilda xato yuz berdi');
    } finally {
      setAnalyzeLoading(false);
    }
  };

  return (
    <div className="dashboard">
      <Header activeStep={step} />
      <div className="dashboard__body">
        <aside className="dashboard__panel dashboard__panel--left">
          <ControlPanel
            point={point}
            startDate={startDate}
            endDate={endDate}
            onStartDateChange={setStartDate}
            onEndDateChange={setEndDate}
            onPointChange={setPoint}
            onSearch={handleSearch}
            loading={searchLoading}
          />
          {searchError && <p className="dashboard__inline-error">{searchError}</p>}
          <div className="dashboard__divider" />
          <DateSelector
            candidates={candidates}
            selectedId={selectedCandidate?.image_id ?? null}
            onSelect={handleSelectCandidate}
            loading={searchLoading}
          />
        </aside>

        <main className="dashboard__panel dashboard__panel--center">
          <MapView point={point} onPick={setPoint} />
        </main>

        <aside className="dashboard__panel dashboard__panel--right">
          <ResultComparison result={result} loading={analyzeLoading} error={analyzeError} />
        </aside>
      </div>
    </div>
  );
}
