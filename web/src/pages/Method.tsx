const pipeline = ['Data', 'Cleaning', 'Models', 'Experiments', 'Evidence cards', 'Website']

export default function Method() {
  return (
    <div className='wrap'>
      <p className='label'>05 / Method</p>
      <h2 className='big' style={{ fontSize: 'clamp(32px, 5vw, 64px)' }}>How it works</h2>
      <div className='rule' />

      <section aria-label='Pipeline'>
        <p className='label' style={{ marginBottom: 12 }}>Pipeline</p>
        <div className='grid3' role='list'>
          {pipeline.map(step => (
            <div
              key={step}
              className='frame'
              role='listitem'
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', minHeight: 76, textAlign: 'center' }}
            >
              {step}
            </div>
          ))}
        </div>
      </section>

      <section className='frame' style={{ marginTop: 16 }}>
        <h3 className='label'>Data credit</h3>
        <p style={{ marginTop: 8 }}>
          LEAD 1.0 — <strong>Verification needed:</strong> confirm and add the exact license and required attribution from the dataset repository.
        </p>
      </section>

      <section className='frame' style={{ marginTop: 16 }}>
        <h3 className='label'>Anomaly detection</h3>
        <ul style={{ margin: '8px 0 0 20px' }}>
          <li>
            <strong>Seasonal baseline / z-score:</strong> compares each hour with readings for the same hour of the week
            in the previous four weeks, using their median and median absolute deviation. The baseline itself uses past readings.
          </li>
          <li>
            <strong>Isolation Forest:</strong> an unsupervised detector fitted on training-building features, without anomaly
            labels. Features include normalized usage, changes over 24 and 168 hours, 24-hour rolling statistics, hour, and day of week.
          </li>
          <li>
            <strong>Energy-TTM residual:</strong> a pretrained EnergyFM forecaster used without project fine-tuning. It predicts
            24 hours from the previous 168 hours; the absolute forecast error is used as the anomaly score.
          </li>
          <li>
            <strong>Energy-TSPulse:</strong> a pretrained EnergyFM reconstruction model used without project fine-tuning. It scores
            non-overlapping 512-hour windows using the maximum squared time-series reconstruction error plus 0.5 times the
            maximum squared FFT error (FFT represents frequency patterns). Scores are averaged across fixed-seed runs, and
            each observed hour in a window receives that window&apos;s score.
          </li>
        </ul>
      </section>

      <section className='frame' style={{ marginTop: 16 }}>
        <h3 className='label'>Forecasting</h3>
        <ul style={{ margin: '8px 0 0 20px' }}>
          <li>
            <strong>Energy-TTM:</strong> the pretrained model forecasts the next 24 hours from the previous 168 hours.
          </li>
          <li>
            <strong>XGBoost:</strong> one forecasting model is fitted on training-building windows before their chronological
            test periods. Its features and targets use strictly observed readings.
          </li>
          <li>
            <strong>Simple baselines:</strong> “same as yesterday” repeats the previous day&apos;s hourly pattern; “same as last week”
            uses the matching hours from the previous week.
          </li>
        </ul>
      </section>

      <section className='frame' style={{ marginTop: 16 }}>
        <h3 className='label'>Split and leakage notes</h3>
        <ul style={{ margin: '8px 0 0 20px' }}>
          <li>
            Buildings are randomly split 70/30 into training and test groups with seed 42. Anomaly thresholds are selected
            using training-building scores and labels only.
          </li>
          <li>
            Forecasting uses a chronological test period: the most recent 90 days of held-out test buildings. The XGBoost
            training windows stop before the corresponding test-period cutoff in training buildings.
          </li>
          <li>
            Anomaly evaluation uses eligible observed hours across the full history of each held-out building, not only a
            later chronological window.
          </li>
          <li>
            Several anomaly scores use whole-series statistics: the seasonal score and Isolation Forest features use a
            building-level median; TTM residuals use the series&apos; median residual; and TSPulse uses the series&apos; mean and
            standard deviation. These include values from the period being evaluated, so the evaluation is not completely
            leakage-free.
          </li>
          <li>
            The EnergyFM models were pretrained on a public corpus; some test data may overlap with it and could favor those models.
          </li>
        </ul>
      </section>

      <section className='frame' style={{ marginTop: 16 }}>
        <h3 className='label'>Limitations</h3>
        <ul style={{ margin: '8px 0 0 20px' }}>
          <li>This is a replay of held-out data, not live data, and it makes no energy-savings claims.</li>
          <li>An alert describes an unusual pattern; it does not establish a physical cause.</li>
          <li>Human anomaly labels are imperfect.</li>
          <li>
            NRMSE here means RMSE divided by the building mean. Other work may define NRMSE differently, so those values
            may not be directly comparable.
          </li>
          <li>
            Project notes report weaker TSPulse results than the other tested anomaly methods; its window-level scoring may
            not suit hour-level evaluation.
          </li>
          <li>Inspection of the LEAD 1.0 dataset schema is still pending.</li>
          <li>Possible overlap between test data and EnergyFM pretraining may favor the foundation models.</li>
        </ul>
      </section>
    </div>
  )
}
