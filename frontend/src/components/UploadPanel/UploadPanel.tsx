import { useRef, useState } from 'react';
import type { UploadFiles } from '../../types';
import './UploadPanel.css';

type UploadKind = 'combined' | 'separate';

interface DropFieldProps {
  label: string;
  help: string;
  file: File | null;
  onChange: (file: File | null) => void;
}

function DropField({ label, help, file, onChange }: DropFieldProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const choose = (files: FileList | null) => onChange(files?.[0] ?? null);

  return (
    <div className="upload-panel__field">
      <span className="upload-panel__label">{label}</span>
      <span className="upload-panel__help">{help}</span>
      <div
        className={`upload-panel__dropzone${dragging ? ' upload-panel__dropzone--dragging' : ''}`}
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') inputRef.current?.click();
        }}
        onDragEnter={(event) => { event.preventDefault(); setDragging(true); }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          choose(event.dataTransfer.files);
        }}
      >
        <input
          ref={inputRef}
          className="upload-panel__file-input"
          type="file"
          accept=".npy,.tif,.tiff"
          onChange={(event) => choose(event.target.files)}
        />
        {file ? (
          <span className="upload-panel__selected">
            <span title={file.name}>{file.name}</span>
            <button type="button" onClick={(event) => { event.stopPropagation(); onChange(null); }}>Remove</button>
          </span>
        ) : (
          <span><strong>Drop file here</strong> or click to browse</span>
        )}
      </div>
    </div>
  );
}

interface UploadPanelProps {
  loading: boolean;
  error: string | null;
  onSubmit: (files: UploadFiles) => void;
}

export function UploadPanel({ loading, error, onSubmit }: UploadPanelProps) {
  const [kind, setKind] = useState<UploadKind>('combined');
  const [combined, setCombined] = useState<File | null>(null);
  const [sar, setSar] = useState<File | null>(null);
  const [s2, setS2] = useState<File | null>(null);
  const [prior, setPrior] = useState<File | null>(null);
  const valid = kind === 'combined' ? Boolean(combined) : Boolean(sar && s2);

  return (
    <div className="upload-panel">
      <section className="upload-panel__section">
        <h2 className="upload-panel__title">Bring your own data (offline demo mode)</h2>
        <p className="upload-panel__hint">
          Run the model on your own preprocessed rasters — no satellite connection needed. Use raw,
          non-normalized SAR dB and Sentinel-2 values. Supported formats: .npy, .tif, .tiff.
        </p>
        <div className="upload-panel__switch" role="radiogroup" aria-label="Upload arrangement">
          <button type="button" className={kind === 'combined' ? 'is-active' : ''} onClick={() => setKind('combined')}>One combined file (15 bands)</button>
          <button type="button" className={kind === 'separate' ? 'is-active' : ''} onClick={() => setKind('separate')}>Two files: radar + optical</button>
        </div>
      </section>

      {kind === 'combined' ? (
        <DropField label="Combined 15-band file (VV, VH, B1–B12)" help="Bands must be in the model’s fixed channel order." file={combined} onChange={setCombined} />
      ) : (
        <>
          <DropField label="SAR file (VV, VH)" help="2 bands in raw dB values." file={sar} onChange={setSar} />
          <DropField label="Sentinel-2 file (B1–B9, B10 optional, B11, B12)" help="12 or 13 bands; B10 is synthesized when absent." file={s2} onChange={setS2} />
        </>
      )}

      <DropField label="Last clear Sentinel-2 image (recommended)" help="12 or 13 raw bands of the same place, taken before the cloudy date. Without it the model sees only radar under thick cloud." file={prior} onChange={setPrior} />

      {error && <p className="upload-panel__error" role="alert">{error}</p>}
      <button
        className="upload-panel__submit"
        type="button"
        disabled={!valid || loading}
        onClick={() => onSubmit({
          ...(kind === 'combined' ? { combined: combined! } : { sar: sar!, s2: s2! }),
          prior: prior ?? undefined,
        })}
      >
        {loading ? 'Running inference…' : 'Run model on my files'}
      </button>
    </div>
  );
}
