import { useRef, useState, useCallback, useEffect } from 'react';
import type { AnalyzeResponse } from '../../types';
import './ResultComparison.css';

interface ResultComparisonProps {
  result: AnalyzeResponse | null;
  loading: boolean;
  error: string | null;
}

function toDataUrl(base64: string): string {
  return `data:image/png;base64,${base64}`;
}

export function ResultComparison({ result, loading, error }: ResultComparisonProps) {
  const [sliderPos, setSliderPos] = useState(50); // %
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

  if (loading) {
    return (
      <div className="result-comparison result-comparison--empty">
        <div className="result-comparison__scan-frame">
          <span className="result-comparison__scan-line" />
        </div>
        <p>Model bulutni olib tashlamoqda…</p>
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
        <p>Natijani ko'rish uchun chapdan bulutli tasvirni tanlang</p>
      </div>
    );
  }

  return (
    <div className="result-comparison">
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
          alt="Bulutdan tozalangan tasvir"
          draggable={false}
        />
        <img
          className="result-comparison__img result-comparison__img--base"
          src={toDataUrl(result.cloudy_img)}
          alt="Original bulutli tasvir"
          draggable={false}
          style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
        />

        <div className="result-comparison__handle" style={{ left: `${sliderPos}%` }}>
          <span className="result-comparison__handle-grip" />
        </div>

        <span className="result-comparison__tag result-comparison__tag--left">Bulutli</span>
        <span className="result-comparison__tag result-comparison__tag--right">Tozalangan</span>
      </div>

      <div className="result-comparison__references">
        <figure>
          <img src={toDataUrl(result.sar_img)} alt="Sentinel-1 SAR VV/VH" />
          <figcaption>
            <strong>SAR — VV/VH grayscale</strong>
            <span>
              Model inputi · {result.metadata.s1_date} · {result.metadata.s1_days_gap} kun farq
            </span>
            <span>
              Sentinel-{result.metadata.s1_platform} · {result.metadata.s1_orbit_pass}
            </span>
          </figcaption>
        </figure>
        <figure>
          <img src={toDataUrl(result.ground_truth_img)} alt="Bulutsiz Sentinel-2 reference" />
          <figcaption>
            <strong>Bulutsiz reference (GT proxy)</strong>
            <span>
              {result.metadata.reference_date} · {result.metadata.reference_cloud_percent}% bulut
            </span>
          </figcaption>
        </figure>
      </div>

      <dl className="result-comparison__meta">
        <div>
          <dt>S2 sana</dt>
          <dd>{result.metadata.s2_date}</dd>
        </div>
        <div>
          <dt>S1 sana</dt>
          <dd>{result.metadata.s1_date}</dd>
        </div>
        <div>
          <dt>ROI cloud mask (≥{result.metadata.cloud_probability_threshold}%)</dt>
          <dd>{result.metadata.cloud_percent}%</dd>
        </div>
        <div>
          <dt>Koordinata</dt>
          <dd>
            {result.metadata.location.lat.toFixed(4)}, {result.metadata.location.lon.toFixed(4)}
          </dd>
        </div>
      </dl>
    </div>
  );
}
