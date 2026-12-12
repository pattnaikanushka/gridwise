import { useJSON, type Metrics } from '../lib/data'

const pct = (x: number) => (x * 100).toFixed(0) + '%'
const fnames: Record<string, string> = { ttm: 'Energy-TTM (zero-shot)', xgb: 'XGBoost (trained on train buildings)', naive24: 'Same as yesterday', naive168: 'Same as last week' }
const anames: Record<string, string> = { zscore: 'Seasonal z-score', iforest: 'Isolation Forest', ttm_residual: 'Energy-TTM forecast residual', tspulse: 'Energy-TSPulse (zero-shot)' }

export default function Lab() {
  const { data: m, error } = useJSON<Metrics>('metrics.json')
  if (error) return <div className='wrap'><p className='label'>{error}</p></div>
  if (!m) return <div className='wrap'><p className='label'>Loading</p></div>
  const scopes: [string, string][] = [['all', 'All forecast windows'], ['clean', 'Windows with no labelled anomaly']]
  return (
    <div className='wrap'>
      <p className='label'>04 / Lab</p>
      <h2 className='big' style={{ fontSize: 'clamp(32px, 5vw, 64px)' }}>What actually happened</h2>
      <p className='label' style={{ margin: '12px 0' }}>{m.forecast.n_test_buildings} test buildings never used for training or choosing thresholds. Median across buildings.</p>
      {scopes.map(([key, title]) => (
        <div className='frame' key={key} style={{ marginTop: 16 }}>
          <p className='label'>Forecasting: next 24 hours. {title}</p>
          <div className='table-scroll' role='region' aria-label={`Forecast metrics: ${title}`} tabIndex={0}>
            <table>
              <thead><tr><th>Method</th><th>MAE median (IQR)</th><th>RMSE median</th><th>NRMSE median</th><th>Beats last-week baseline</th></tr></thead>
              <tbody>
                {Object.entries(m.forecast.results[key] ?? {}).map(([name, r]) => (
                  <tr key={name}>
                    <td>{fnames[name] ?? name}</td>
                    <td>{r.mae_median.toFixed(2)} ({r.mae_q25.toFixed(2)} to {r.mae_q75.toFixed(2)})</td>
                    <td>{r.rmse_median.toFixed(2)}</td>
                    <td>{r.nrmse_median.toFixed(3)}</td>
                    <td>{name === 'naive168' ? 'baseline' : pct(r.win_rate_vs_naive168)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ))}
      <div className='frame' style={{ marginTop: 16 }}>
        <p className='label'>Anomaly detection against human labels. Share of truly anomalous hours in test: {pct(m.anomaly.test_anomaly_rate)}</p>
        <div className='table-scroll' role='region' aria-label='Anomaly detection metrics' tabIndex={0}>
          <table>
            <thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUPRC</th><th>Event recall</th></tr></thead>
            <tbody>
              {Object.entries(m.anomaly.methods).map(([name, r]) => (
                <tr key={name}>
                  <td>{anames[name] ?? name}</td>
                  <td>{r.precision.toFixed(2)}</td><td>{r.recall.toFixed(2)}</td><td>{r.f1.toFixed(2)}</td><td>{r.auprc.toFixed(2)}</td>
                  <td>{r.event_recall === null ? '-' : pct(r.event_recall)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className='label' style={{ marginTop: 8 }}>Thresholds were chosen on train buildings only. A method with no row was not evaluated.</p>
      </div>
      <div className='frame' style={{ marginTop: 16 }}>
        <p className='label'>Limits we state openly</p>
        <ul style={{ marginLeft: 20, marginTop: 8 }}>
          <li>Replay of held-out data. Not deployed, not live, no energy savings claimed.</li>
          <li>The EnergyFM models were pretrained on a large public corpus. Some of our test data may overlap with it. That would favour the foundation model.</li>
          <li>NRMSE here is RMSE divided by the building mean. The papers may define it differently, so do not compare numbers across.</li>
          <li>Dataset labels are human annotations and are not perfect.</li>
          <li>An alert says something looks unusual. It never says why.</li>
        </ul>
      </div>
    </div>
  )
}