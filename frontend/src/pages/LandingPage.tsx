import './LandingPage.css';

interface LandingPageProps {
  onStartAnalysis: () => void;
}

function OrbitMark() {
  return <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="3" /><path d="M12 3v18M4.3 7.6a15 15 0 0 1 15.4 0M4.3 16.4a15 15 0 0 0 15.4 0" /></svg>;
}

export function LandingPage({ onStartAnalysis }: LandingPageProps) {
  return (
    <div className="landing">
      <header className="landing__header">
        <a className="landing__brand" href="#top" aria-label="AgroCloud overview">
          <span className="landing__mark"><OrbitMark /></span>
          <span>AgroCloud</span>
        </a>
        <button className="landing__nav-action" type="button" onClick={onStartAnalysis}>Start analysis <span aria-hidden="true">→</span></button>
      </header>

      <main id="top">
        <section className="landing__hero landing__container">
          <div className="landing__copy">
            <p className="landing__eyebrow">Crop monitoring from space, Uzbekistan</p>
            <h1>See how your field grows, even under clouds.</h1>
            <p className="landing__lede">Pick a field and a season. The model removes clouds from satellite images using radar and the last clear image, then shows plant condition, new water on the field and the vegetation curve for the season.</p>
            <div className="landing__actions">
              <button className="landing__button landing__button--primary" type="button" onClick={onStartAnalysis}>Start analysis <span aria-hidden="true">→</span></button>
            </div>
          </div>

          <div className="landing__workflow-panel" aria-label="Application workflow overview">
            <div className="landing__panel-head"><span>Analysis workflow</span><span>01—03</span></div>
            <ol className="landing__flow">
              <li><span className="landing__flow-number">01</span><div><strong>Choose location</strong><p>Enter coordinates or select the patch centre on the map.</p></div></li>
              <li><span className="landing__flow-number">02</span><div><strong>Pick a scene by date</strong><p>Review returned dates, previews, and cloud coverage.</p></div></li>
              <li><span className="landing__flow-number">03</span><div><strong>Field report</strong><p>See the restored image, plant condition, possible flooding and the season curve.</p></div></li>
            </ol>
          </div>
        </section>

      </main>
    </div>
  );
}
