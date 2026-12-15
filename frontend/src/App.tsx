import { lazy, Suspense, useEffect, useState } from 'react';
import { LandingPage } from './pages/LandingPage';

// The map and API client are only needed after the landing page.
const Dashboard = lazy(() => import('./pages/Dashboard').then((m) => ({ default: m.Dashboard })));

function App() {
  const [isAnalysisRoute, setIsAnalysisRoute] = useState(() => window.location.hash === '#/analysis');

  useEffect(() => {
    const syncRoute = () => setIsAnalysisRoute(window.location.hash === '#/analysis');
    window.addEventListener('hashchange', syncRoute);
    return () => window.removeEventListener('hashchange', syncRoute);
  }, []);

  const openAnalysis = () => { window.location.hash = '/analysis'; };
  const openHome = () => {
    window.location.hash = '';
    requestAnimationFrame(() => window.scrollTo({ top: 0, behavior: 'smooth' }));
  };

  return isAnalysisRoute
    ? <Suspense fallback={null}><Dashboard onHome={openHome} /></Suspense>
    : <LandingPage onStartAnalysis={openAnalysis} />;
}

export default App;
