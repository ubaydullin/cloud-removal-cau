import type { AnalysisResult } from '../../types';
import './FieldReport.css';

const LEVELS = [
  ['dense', 'Dense', '#16703a'],
  ['moderate', 'Moderate', '#68ba5c'],
  ['sparse', 'Sparse or weak', '#cde294'],
  ['bare', 'No green vegetation', '#b09876'],
] as const;

// Below this, speckle and normal irrigation look the same as a small flood.
const FLOOD_PERCENT = 5;

export function FieldReport({ result }: { result: AnalysisResult }) {
  const { vegetation, water } = result.metadata;
  if (!vegetation || !result.vegetation_img) return null;
  const flooded = water ? water.new >= FLOOD_PERCENT : false;

  return (
    <section className="field-report" aria-label="Field report">
      <h3>Field report</h3>
      <div className="field-report__cards">
        <article>
          <img src={`data:image/png;base64,${result.vegetation_img}`} alt="Vegetation level map of the restored image" />
          <div>
            <h4>Plant condition</h4>
            <p className="field-report__verdict">Mean NDVI {vegetation.mean_ndvi.toFixed(2)}</p>
            <ul>
              {LEVELS.map(([key, label, color]) => (
                <li key={key}><i style={{ background: color }} />{label}<strong>{vegetation[key]}%</strong></li>
              ))}
            </ul>
            {vegetation.declined !== null && (
              <p>{vegetation.declined}% of the patch lost greenness since the last clear image.{vegetation.declined > 0 && ' Harvest, drought, flooding or disease can all cause this.'}</p>
            )}
          </div>
        </article>

        <article>
          {water && result.water_img ? (
            <>
              <img src={`data:image/png;base64,${result.water_img}`} alt="Map of usual and new open water from radar" />
              <div>
                <h4>Flooding</h4>
                <p className={'field-report__verdict' + (flooded ? ' is-alert' : '')}>
                  {flooded ? `Possible flooding: ${water.new}% of the patch` : 'No large new water found'}
                </p>
                <ul>
                  <li><i style={{ background: '#ff5436' }} />New water<strong>{water.new}%</strong></li>
                  <li><i style={{ background: '#408cff' }} />Usual water<strong>{water.usual}%</strong></li>
                </ul>
                <p>Radar sees water through clouds. New water can also be field irrigation. Water under tall plants may be missed.</p>
              </div>
            </>
          ) : (
            <div>
              <h4>Flooding</h4>
              <p>No earlier radar image from the same orbit, so new water cannot be checked here.</p>
            </div>
          )}
        </article>
      </div>
    </section>
  );
}
