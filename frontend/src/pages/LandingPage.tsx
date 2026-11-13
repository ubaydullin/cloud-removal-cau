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
        <a className="landing__brand" href="#top" aria-label="Cloud Removal overview">
          <span className="landing__mark"><OrbitMark /></span>
          <span>Cloud Removal</span>
        </a>
        <button className="landing__nav-action" type="button" onClick={onStartAnalysis}>Start analysis <span aria-hidden="true">→</span></button>
      </header>

      <main id="top">
        <section className="landing__hero landing__container">
          <div className="landing__copy">
            <p className="landing__eyebrow">Sentinel image comparison</p>
            <h1>Review cloudy Sentinel‑2 imagery with a matched Sentinel‑1 input.</h1>
            <p className="landing__lede">Select a point and date range, choose a returned Sentinel‑2 image, then compare the original image with the cloud-removal model output.</p>
            <div className="landing__actions">
              <button className="landing__button landing__button--primary" type="button" onClick={onStartAnalysis}>Start analysis <span aria-hidden="true">→</span></button>
            </div>
          </div>

          <div className="landing__workflow-panel" aria-label="Application workflow overview">
            <div className="landing__panel-head"><span>Analysis workflow</span><span>01—03</span></div>
            <ol className="landing__flow">
              <li><span className="landing__flow-number">01</span><div><strong>Select point</strong><p>Enter coordinates or select the patch centre on the map.</p></div></li>
              <li><span className="landing__flow-number">02</span><div><strong>Select Sentinel‑2 image</strong><p>Review returned dates, previews, and patch cloud coverage.</p></div></li>
              <li><span className="landing__flow-number">03</span><div><strong>Compare result</strong><p>View the original, model output, SAR visualization, and reference image.</p></div></li>
            </ol>
          </div>
        </section>

      </main>
    </div>
  );
}
