import { useJSON, type Metrics } from '../lib/data'

const pct = (x: number) => (x * 100).toFixed(0) + '%'
const f2 = (x: number) => x.toFixed(2)
const fnames: Record<string, string> = { ttm: 'Energy-TTM (zero-shot)', xgb: 'XGBoost (trained on train buildings)', naive24: 'Same as yesterday', naive168: 'Same as last week' }
const anames: Record<string, string> = { zscore: 'Seasonal z-score', iforest: 'Isolation Forest', ttm_residual: 'Energy-TTM forecast residual', tspulse: 'Energy-TSPulse (zero-shot)' }

export default function Lab() {
  const { data: m, error } = useJSON<Metrics>('metrics.json')
  if (error) return <div className='wrap'><p className='label'>{error}</p></div>
  if (!m) return <div className='wrap'><p className='label'>Loading</p></div>

  const rate = m.anomaly.test_anomaly_rate
  const b = m.anomaly_blocks
  const share = b.n_anomalous_test_blocks / b.n_test_blocks
  const flagAllF1 = (2 * share) / (1 + share)
  const w = m.forecast.windows_per_building
  const scopes: [string, string][] = [['all', 'All forecast windows'], ['clean', 'Windows with no labelled anomaly']]

  return (
    <div className='wrap'>
      <p className='label'>04 / Lab</p>
      <h2 className='big' style={{ fontSize: 'clamp(32px, 5vw, 64px)' }}>What actually happened</h2>
      <p className='label' style={{ margin: '12px 0' }}>
        {m.forecast.n_test_buildings} test buildings, never used for training or for choosing thresholds. Median across buildings.
        Forecast windows need all 168 context hours and all 24 target hours to be real readings ({w.min} to {w.max} windows per building, median {w.median}).
      </p>

      {scopes.map(([key, title]) => (
        <div className='frame' key={key} style={{ marginTop: 16 }}>
          <p className='label'>Forecasting: next 24 hours. {title}</p>
          <div className='table-scroll' role='region' aria-label={`${title} forecasting metrics`} tabIndex={0}>
            <table>
              <thead><tr><th>Method</th><th>MAE median (IQR)</th><th>RMSE median</th><th>NRMSE median</th><th>Beats last-week baseline</th></tr></thead>
              <tbody>
                {Object.entries(m.forecast.results[key] ?? {}).map(([name, r]) => (
                  <tr key={name}>
                    <td>{fnames[name] ?? name}</td>
                    <td>{f2(r.mae_median)} ({f2(r.mae_q25)} to {f2(r.mae_q75)})</td>
                    <td>{f2(r.rmse_median)}</td>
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
        <p className='label'>
          Anomaly detection, hour by hour. {m.anomaly.n_scored_hours.toLocaleString()} scored hours, {pct(rate)} of them anomalous
          (a detector with no skill would score an AUPRC of about {rate.toFixed(3)}).
        </p>
        <div className='table-scroll' role='region' aria-label='Hourly anomaly metrics' tabIndex={0}>
          <table>
            <thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUPRC</th><th>AUPRC vs no skill</th><th>Event recall</th><th>Hours flagged</th></tr></thead>
            <tbody>
              {Object.entries(m.anomaly.methods).map(([name, r]) => (
                <tr key={name}>
                  <td>{anames[name] ?? name}</td>
                  <td>{f2(r.precision)}</td><td>{f2(r.recall)}</td><td>{f2(r.f1)}</td><td>{r.auprc.toFixed(3)}</td>
                  <td>{(r.auprc / rate).toFixed(1)}x</td>
                  <td>{r.event_recall === null ? '-' : pct(r.event_recall)}</td>
                  <td>{(r.flag_rate * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className='label' style={{ marginTop: 8 }}>Thresholds were chosen on train buildings only. Only real readings are scored.</p>
      </div>

      <div className='frame' style={{ marginTop: 16 }}>
        <p className='label'>
          Supplementary: {b.block_hours}-hour blocks, the native resolution of Energy-TSPulse. {b.n_test_blocks} test blocks, {b.n_anomalous_test_blocks} of them anomalous.
        </p>
        <p style={{ margin: '8px 0' }}>
          {pct(share)} of blocks are anomalous, because a block counts as anomalous if any hour in it is. A detector that flagged every block would get
          precision {f2(share)}, recall 100% and F1 {f2(flagAllF1)}. Compare AUPRC with {f2(share)}, not F1 with zero.
        </p>
        <div className='table-scroll' role='region' aria-label='Anomaly metrics by 512-hour block' tabIndex={0}>
          <table>
            <thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUPRC</th><th>AUPRC vs no skill</th></tr></thead>
            <tbody>
              {Object.entries(b.methods).map(([name, r]) => (
                <tr key={name}>
                  <td>{anames[name] ?? name}</td>
                  <td>{f2(r.precision)}</td><td>{f2(r.recall)}</td><td>{f2(r.f1)}</td><td>{r.auprc.toFixed(3)}</td>
                  <td>{(r.auprc / share).toFixed(2)}x</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className='label' style={{ marginTop: 8 }}>{b.note}</p>
      </div>

      <div className='frame' style={{ marginTop: 16 }}>
        <p className='label'>Limits we state openly</p>
        <ul style={{ marginLeft: 20, marginTop: 8 }}>
          <li>Replay of held-out data. Not deployed, not live, no energy savings claimed.</li>
          <li>Energy-TSPulse applies random masking at inference. We average five fixed seeds so results repeat. Its hour-level scores are weak because it scores whole {b.block_hours}-hour windows.</li>
          <li>The EnergyFM models were pretrained on a large public corpus. Substantial overlap with our test data is likely and unverified, which would favour the foundation models.</li>
          <li>NRMSE here is RMSE divided by the building mean. The papers may define it differently, so do not compare numbers across.</li>
          <li>With {m.forecast.n_test_buildings} test buildings, one building moves a win rate by about {(100 / m.forecast.n_test_buildings).toFixed(1)} points. We ran no significance tests.</li>
          <li>Dataset labels are human annotations and are not perfect.</li>
          <li>An alert says something looks unusual. It never says why.</li>
        </ul>
      </div>
    </div>
  )
}