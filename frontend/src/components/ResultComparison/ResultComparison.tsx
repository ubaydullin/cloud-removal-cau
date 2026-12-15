import { useRef, useState, useCallback, useEffect } from 'react';
import type { AnalysisResult, UploadAnalyzeResponse } from '../../types';
import { FieldReport } from '../FieldReport/FieldReport';
import './ResultComparison.css';

interface ResultComparisonProps {
  result: AnalysisResult | null;
  loading: boolean;
  error: string | null;
}

function toDataUrl(base64: string): string {
  return `data:image/png;base64,${base64}`;
}

export function ResultComparison({ result, loading, error }: ResultComparisonProps) {
  const [sliderPos, setSliderPos] = useState(50);
  const [warningsDismissed, setWarningsDismissed] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  const updateFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSliderPos(Math.min(100, Math.max(0, pct)));
  }, []);

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (draggingRef.current) updateFromClientX(e.clientX);
    };
    const onUp = () => {
      draggingRef.current = false;
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [updateFromClientX]);

  useEffect(() => setWarningsDismissed(false), [result]);

  if (loading) {
    return (
      <div className="result-comparison result-comparison--empty">
        <div className="result-comparison__scan-frame">
          <span className="result-comparison__scan-line" />
        </div>
        <p>Running cloud-removal inference…</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="result-comparison result-comparison--empty result-comparison--error">
        <p>{error}</p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="result-comparison result-comparison--empty">
        <p>Select a Sentinel-2 image to compare the model output.</p>
      </div>
    );
  }

  const isUpload = result.ground_truth_img === null;
  const upload = isUpload ? result as UploadAnalyzeResponse : null;
  const warnings = [...(upload?.metadata.warnings ?? [])];
  if (!isUpload && result.metadata.cloud_percent < 20) warnings.push('There is little cloud on this date. The model output stays close to the last clear image, so trust the Sentinel-2 input where it is clear.');
  if (!result.prior_img) warnings.push('No earlier clear image was available, so areas under thick cloud are a rough guess from radar only.');

  return (
    <div className="result-comparison">
      {warnings.length > 0 && !warningsDismissed && (
        <div className="result-comparison__warning" role="alert">
          <span>{warnings.join(' ')}</span>
          <button type="button" onClick={() => setWarningsDismissed(true)} aria-label="Dismiss warnings">×</button>
        </div>
      )}
      <div
        className="result-comparison__frame"
        ref={containerRef}
        onPointerDown={(e) => {
          draggingRef.current = true;
          updateFromClientX(e.clientX);
        }}
      >
        <img
          className="result-comparison__img result-comparison__img--base"
          src={toDataUrl(result.cleaned_img)}
          alt="Cloud-removal model output"
          draggable={false}
        />
        <img
          className="result-comparison__img result-comparison__img--base"
          src={toDataUrl(result.cloudy_img)}
          alt="Original Sentinel-2 image"
          draggable={false}
          style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
        />

        <div className="result-comparison__handle" style={{ left: `${sliderPos}%` }}>
          <span className="result-comparison__handle-grip" />
        </div>

        <span className="result-comparison__tag result-comparison__tag--left">Sentinel-2 input</span>
        <span className="result-comparison__tag result-comparison__tag--right">Model output</span>
      </div>

      <FieldReport result={result} />

      <div className={`result-comparison__references`}>
        <figure>
          <img src={toDataUrl(result.sar_img)} alt="Sentinel-1 VV/VH SAR visualization" />
          <figcaption>
            <strong>Sentinel-1 SAR — VV/VH visualization</strong>
            {isUpload ? <span>Uploaded model input</span> : <>
              <span>Model input · {result.metadata.s1_date} · {result.metadata.s1_days_gap}-day difference</span>
              <span>Sentinel-{result.metadata.s1_platform} · {result.metadata.s1_orbit_pass}</span>
            </>}
          </figcaption>
        </figure>
        {result.prior_img && <figure>
          <img src={toDataUrl(result.prior_img)} alt="Last clear Sentinel-2 image before the cloudy date" />
          <figcaption>
            <strong>Last clear Sentinel-2 image</strong>
            <span>Model input{!isUpload && result.metadata.prior_date ? ` · ${result.metadata.prior_date}` : ''}</span>
          </figcaption>
        </figure>}
        {!isUpload && <figure>
          <img src={toDataUrl(result.ground_truth_img)} alt="Low-cloud Sentinel-2 reference image" />
          <figcaption>
            <strong>Reference for checking (not seen by the model)</strong>
            <span>
              {result.metadata.reference_date} · {result.metadata.reference_cloud_percent}% cloud
            </span>
          </figcaption>
        </figure>}
      </div>

      {!isUpload && <dl className="result-comparison__meta">
        <div>
          <dt>Sentinel-2 date</dt>
          <dd>{result.metadata.s2_date}</dd>
        </div>
        <div>
          <dt>Matched Sentinel-1 date</dt>
          <dd>{result.metadata.s1_date}</dd>
        </div>
        <div>
          <dt>Patch cloud mask (≥{result.metadata.cloud_probability_threshold}%)</dt>
          <dd>{result.metadata.cloud_percent}%</dd>
        </div>
        <div>
          <dt>Patch centre</dt>
          <dd>
            {result.metadata.location.lat.toFixed(4)}, {result.metadata.location.lon.toFixed(4)}
          </dd>
        </div>
      </dl>}

      {isUpload && (
        <details className="result-comparison__diagnostics">
          <summary>Diagnostics <span>raw / normalized channel statistics</span></summary>
          <pre>{JSON.stringify(upload!.metadata, null, 2)}</pre>
        </details>
      )}
    </div>
  );
}
