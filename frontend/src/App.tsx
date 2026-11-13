import { useEffect, useState } from 'react';
import { Dashboard } from './pages/Dashboard';
import { LandingPage } from './pages/LandingPage';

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
    ? <Dashboard onHome={openHome} />
    : <LandingPage onStartAnalysis={openAnalysis} />;
}

export default App;
