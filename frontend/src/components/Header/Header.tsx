import type { BackendStatus } from '../../types';
import './Header.css';

export type Step = 'locate' | 'select' | 'result';

interface HeaderProps {
  activeStep: Step;
  onHome: () => void;
  status?: BackendStatus | null;
  onStepClick?: (step: Step) => void;
  maxReached?: Step;
}

const STEPS: { id: Step; label: string; index: string }[] = [
  { id: 'locate', label: 'Choose location', index: '01' },
  { id: 'select', label: 'Pick a scene by date', index: '02' },
  { id: 'result', label: 'Compare output', index: '03' },
];

const ORDER: Record<Step, number> = { locate: 0, select: 1, result: 2 };

export function Header({ activeStep, onHome, status, onStepClick, maxReached = 'locate' }: HeaderProps) {
  const activeIndex = STEPS.findIndex((s) => s.id === activeStep);
  const neural = status?.model_mode === 'neural';
  const gee = status?.gee_ready;

  return (
    <header className="app-header">
      <button className="app-header__brand" type="button" onClick={onHome} aria-label="Return to overview">
        <span className="app-header__mark" aria-hidden="true"><svg viewBox="0 0 32 32" fill="none"><path d="M8.4 19.8c3.8 3.7 10 3.6 13.7-.3 2.5-2.6 3.2-6.3 2.1-9.5-4.1-1.4-8.8-.3-11.8 2.9-2.1 2.2-3.3 4.9-4 6.9Z" fill="currentColor" fillOpacity=".85"/><path d="M6.4 23.3c7.7 2.3 15.8-2.1 18.1-9.8.4-1.4.6-2.8.5-4.2M8.4 19.8c3.8 3.7 10 3.6 13.7-.3 2.5-2.6 3.2-6.3 2.1-9.5-4.1-1.4-8.8-.3-11.8 2.9-2.1 2.2-3.3 4.9-4 6.9Z" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round"/><path d="m23.5 5 .4 1.2 1.2.4-1.2.4-.4 1.2-.4-1.2-1.2-.4 1.2-.4.4-1.2Z" fill="currentColor"/></svg></span>
        <div className="app-header__title">
          <span className="app-header__subtitle">Cloud Removal</span>
        </div>
      </button>

      <ol className="app-header__steps">
        {STEPS.map((step, i) => {
          const reachable = i <= ORDER[maxReached] || i <= activeIndex;
          return (
            <li key={step.id}>
              <button
                type="button"
                className={
                  'app-header__step' +
                  (i === activeIndex ? ' is-active' : '') +
                  (i < activeIndex ? ' is-done' : '') +
                  (reachable ? ' is-reachable' : '')
                }
                disabled={!reachable || i === activeIndex}
                onClick={() => reachable && onStepClick?.(step.id)}
                title={reachable ? `Go back to: ${step.label}` : undefined}
              >
                <span className="app-header__step-index">{step.index}</span>
                <span className="app-header__step-label">{step.label}</span>
              </button>
            </li>
          );
        })}
      </ol>

      <div className="app-header__status" aria-live="polite">
        <span
          className={'app-header__badge ' + (status ? (gee ? 'is-ok' : 'is-warn') : 'is-unknown')}
          title="Google Earth Engine supplies the satellite imagery. If offline, only the upload mode works."
        >
          {status ? (gee ? 'Satellite data · live' : 'Satellite data · offline') : 'Satellite data · …'}
        </span>
        <span
          className={'app-header__badge ' + (status ? (neural ? 'is-ok' : 'is-warn') : 'is-unknown')}
          title={neural
            ? 'Attention U-Net trained on regional satellite data is loaded'
            : 'Trained checkpoint not loaded — a classical interpolation fallback is used instead'}
        >
          {status
            ? neural
              ? 'AI model · Attention U-Net'
              : 'AI model · interpolation fallback'
            : 'AI model · …'}
        </span>
      </div>

      <button className="app-header__home" type="button" onClick={onHome}>← About project</button>
    </header>
  );
}
