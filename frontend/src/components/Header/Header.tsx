import './Header.css';

export type Step = 'locate' | 'select' | 'result';

interface HeaderProps {
  activeStep: Step;
}

const STEPS: { id: Step; label: string; index: string }[] = [
  { id: 'locate', label: 'Hududni tanlash', index: '01' },
  { id: 'select', label: 'Bulutli tasvirni tanlash', index: '02' },
  { id: 'result', label: 'Natija', index: '03' },
];

export function Header({ activeStep }: HeaderProps) {
  const activeIndex = STEPS.findIndex((s) => s.id === activeStep);

  return (
    <header className="app-header">
      <div className="app-header__brand">
        <span className="app-header__mark" aria-hidden="true" />
        <div className="app-header__title">
          <span className="app-header__name">Uzcosmos</span>
          <span className="app-header__subtitle">Cloud Removal</span>
        </div>
      </div>

      <ol className="app-header__steps">
        {STEPS.map((step, i) => (
          <li
            key={step.id}
            className={
              'app-header__step' +
              (i === activeIndex ? ' is-active' : '') +
              (i < activeIndex ? ' is-done' : '')
            }
          >
            <span className="app-header__step-index">{step.index}</span>
            <span className="app-header__step-label">{step.label}</span>
          </li>
        ))}
      </ol>
    </header>
  );
}
