import type { ReactNode } from 'react'
import { useJSON, type Metrics } from '../lib/data'

const num = (x: number | undefined) => (x === undefined ? '...' : x.toLocaleString())

const go = (id: string) => {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  document.getElementById(id)?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
}

const sections: [string, string][] = [
  ['pipeline', 'Pipeline'], ['detectors', 'Detectors'], ['forecasting', 'Forecasting'],
  ['evaluation', 'Evaluation'], ['leakage', 'Leakage and overlap'], ['limits', 'Limitations'], ['credit', 'Data credit'],
]

const pipeline: [string, string, string][] = [
  ['01', 'Data', 'LEAD 1.0 small training release: 200 commercial-building meters, hourly readings for 2016, with human-annotated anomaly labels.'],
  ['02', 'Cleaning', 'Every building gets a full hourly grid. Gaps of up to 3 hours are filled and flagged. Only real readings are ever scored.'],
  ['03', 'Models', 'Four forecasting methods and four anomaly detectors, described below.'],
  ['04', 'Experiments', 'Forecasts for the last 90 days of unseen buildings. Anomaly detection against human labels, with thresholds chosen on training buildings only.'],
  ['05', 'Evidence cards', 'Rule-based text for each flagged period: what looks unusual and what to check, never the cause.'],
  ['06', 'Website', 'A static site that reads the exported results. It does not run the models.'],
]

interface Card { name: string; kind: string; how: string; fitted: string; resolution: string; caveat: string }

const detectors: Card[] = [
  {
    name: 'Seasonal z-score', kind: 'statistical',
    how: 'Compares each hour with the same hour of the week over the previous four weeks, using their median and median absolute deviation, with a small floor so flat histories do not explode. Higher means more unusual.',
    fitted: 'Nothing is fitted. It uses only earlier readings of the same building.',
    resolution: 'Per hour.',
    caveat: 'The floor uses the median level of the whole year for that building.',
  },
  {
    name: 'Isolation Forest', kind: 'unsupervised',
    how: 'Scores how easy each hour is to isolate from normal hours. Features: usage divided by the building median, change over 24 and 168 hours, 24-hour rolling mean and spread, hour of day and day of week.',
    fitted: 'Up to 300,000 hours from the training buildings, without labels.',
    resolution: 'Per hour.',
    caveat: 'Usage is divided by the whole-year median of each building.',
  },
  {
    name: 'Energy-TTM residual', kind: 'pretrained forecaster',
    how: 'Energy-TTM forecasts the next 24 hours every day at 00:00 from the previous 168 hours, which must all be real readings. The score is the absolute forecast error divided by the median error of that building.',
    fitted: 'Not fine-tuned. Pretrained by EnergyFM.',
    resolution: 'Per hour, from a daily forecast.',
    caveat: 'Hours without a clean 168-hour history cannot be scored. The scaling uses the median error over the whole year.',
  },
  {
    name: 'Energy-TSPulse', kind: 'pretrained reconstruction model',
    how: 'Cuts the series into non-overlapping 512-hour windows, reconstructs each, and scores a window as the largest squared time error plus 0.5 times the largest squared FFT (frequency pattern) error. Missing and filled hours are replaced by the building median before scoring and are never graded.',
    fitted: 'Not fine-tuned (model revision 512-comm).',
    resolution: 'Whole 512-hour windows: every hour in a window receives the window score.',
    caveat: 'The model masks its input at random when it runs. We average five fixed seeds so results repeat. The series is normalised with its own mean and standard deviation.',
  },
]

const forecasters: [string, string][] = [
  ['Energy-TTM', 'Pretrained EnergyFM forecaster used without fine-tuning. The input is divided by its own mean and the forecast is scaled back.'],
  ['XGBoost', 'One global model trained on windows from the training buildings, using only time before the test period. Features: values 24, 48 and 168 hours earlier, recent mean and spread, hour, weekday and forecast step, scaled by the recent average of the building.'],
  ['Same as yesterday', 'Repeats the previous 24 hours.'],
  ['Same as last week', 'Repeats the same hours from the previous week.'],
]

function Section({ id, no, title, children }: { id: string; no: string; title: string; children: ReactNode }) {
  return (
    <section id={id} style={{ marginTop: 56, scrollMarginTop: 72 }}>
      <p className='label'>{no}</p>
      <h3 className='sec'>{title}</h3>
      {children}
    </section>
  )
}

export default function Method() {
  const { data: m } = useJSON<Metrics>('metrics.json')
  const f = m?.forecast
  const a = m?.anomaly
  const w = f?.windows_per_building
  const glance: [string, string][] = [
    ['Buildings', f ? f.n_train_buildings + ' train / ' + f.n_test_buildings_in_split + ' test (random split, seed 42)' : '...'],
    ['Test buildings evaluated', f ? f.n_test_buildings + ' of ' + f.n_test_buildings_in_split : '...'],
    ['Forecast', '168 h of context to the next 24 h'],
    ['Test period', 'last 90 days of each test building'],
    ['Real-reading windows per building', w ? w.min + ' to ' + w.max + ' (median ' + w.median + ')' : '...'],
    ['Anomaly hours scored', a ? num(a.n_scored_hours) + ' (' + num(a.n_anomalous_scored_hours) + ' anomalous)' : '...'],
  ]

  return (
    <div className='wrap'>
      <p className='label'>05 / Method</p>
      <h2 className='big' style={{ fontSize: 'clamp(32px, 5vw, 64px)' }}>How it works</h2>
      <p className='muted' style={{ marginTop: 12, maxWidth: 720 }}>
        Everything on this site is computed by code and exported to one results file. This page explains how, and where the results should be treated with care.
      </p>
      <div className='navrow'>
        {sections.map(([id, name]) => <button key={id} onClick={() => go(id)}>{name}</button>)}
      </div>

      <div className='cards'>
        {glance.map(([k, v]) => (
          <div className='frame' key={k}>
            <span className='label'>{k}</span>
            <p style={{ marginTop: 6 }}>{v}</p>
          </div>
        ))}
      </div>

      <Section id='pipeline' no='01' title='Pipeline'>
        <div className='flow'>
          {pipeline.map(([no, name, text]) => (
            <div className='step' key={no}>
              <b>{no}</b>
              <strong>{name}</strong>
              <p>{text}</p>
            </div>
          ))}
        </div>
      </Section>

      <Section id='detectors' no='02' title='Anomaly detectors'>
        <div className='cards'>
          {detectors.map(d => (
            <div className='frame' key={d.name}>
              <span className='tag plain'>{d.kind}</span>
              <h4 style={{ marginTop: 10 }}>{d.name}</h4>
              <dl className='facts'>
                <dt>How it scores</dt><dd>{d.how}</dd>
                <dt>Fitted on</dt><dd>{d.fitted}</dd>
                <dt>Resolution</dt><dd>{d.resolution}</dd>
                <dt>Caveat</dt><dd>{d.caveat}</dd>
              </dl>
            </div>
          ))}
        </div>
        <p className='label' style={{ marginTop: 12 }}>
          Labels are used for one thing only: choosing each alert threshold on the training buildings. No detector is fitted to labels.
        </p>
      </Section>

      <Section id='forecasting' no='03' title='Forecasting'>
        <div className='frame'>
          <p className='label'>The strict window rule, for every method, in training and in testing</p>
          <div className='bars'>
            <div style={{ flex: 168 }}>context: 168 real hourly readings</div>
            <div style={{ flex: 24 }}>target: 24 real</div>
          </div>
          <p>
            A forecast counts only if all 192 hours are real readings. Hours that were missing or filled are never counted.
            Forecasts are made every day at 00:00 over the last 90 days of each test building.
          </p>
        </div>
        <div className='cards' style={{ marginTop: 16 }}>
          {forecasters.map(([name, text]) => (
            <div className='frame' key={name}>
              <h4>{name}</h4>
              <p className='muted' style={{ marginTop: 6 }}>{text}</p>
            </div>
          ))}
        </div>
        <p className='label' style={{ marginTop: 12 }}>
          MAE is the average error in kWh. RMSE penalises large errors more. NRMSE here is RMSE divided by the mean of the real values (our definition).
          Win rate is the share of test buildings where a method has a lower MAE than same-as-last-week.
        </p>
      </Section>

      <Section id='evaluation' no='04' title='How anomalies are scored'>
        <ul style={{ marginLeft: 20 }}>
          <li>Only real readings are scored, after a 4-week warm-up (the first 672 hours), and only where all four detectors have a score, so the comparison is fair.</li>
          <li>
            That left {num(a?.n_scored_hours)} hours, of which {num(a?.n_anomalous_scored_hours)} are labelled anomalous. The test buildings have 12,556 labelled anomalous
            hours in total (from the dataset inspection), so many labelled hours cannot be scored. Anomalies cluster around outages, where there is no clean history. Results describe the scorable subset only.
          </li>
          <li>Thresholds are the best-F1 cut-offs on the training buildings and are then applied unchanged to the test buildings.</li>
          <li>
            Anomaly evaluation covers the whole year of each held-out building, not only a later chronological window.
            A supplementary table scores 512-hour blocks, the native resolution of Energy-TSPulse. See the Lab page.
          </li>
        </ul>
      </Section>

      <Section id='leakage' no='05' title='Leakage and overlap'>
        <div className='cards'>
          <div className='frame'>
            <span className='tag plain'>what we did</span>
            <ul style={{ margin: '12px 0 0 20px' }}>
              <li>Buildings are split 70/30 at random with seed 42. Test buildings are never used to fit a model or choose a threshold.</li>
              <li>XGBoost training windows stop before the start of the test period of each building.</li>
              <li>Thresholds come from training-building scores and labels only.</li>
              <li>The strict real-reading rule applies to every forecasting method.</li>
            </ul>
          </div>
          <div className='frame'>
            <span className='tag medium'>known risks</span>
            <ul style={{ margin: '12px 0 0 20px' }}>
              <li>
                Several scores use whole-series statistics: the seasonal floor and Isolation Forest features use a building median, the TTM residual uses the median residual
                of the series, and Energy-TSPulse uses the mean and standard deviation of the series. These include values from the period being evaluated,
                so the evaluation is not completely leakage-free.
              </li>
              <li>
                Likely pretraining overlap. LEAD annotates the ASHRAE Great Energy Predictor III data, and EnergyBench, the corpus the EnergyFM models were
                trained on, includes BDG-2, which comes from the same competition data. We have not matched buildings one by one, but substantial overlap is likely.
                It would favour Energy-TTM and Energy-TSPulse.
              </li>
              <li>
                Buildings were split at random. If buildings from the same site fall on both sides, they may be correlated. The file has no site identifier.
              </li>
            </ul>
          </div>
        </div>
      </Section>

      <Section id='limits' no='06' title='Limitations'>
        <details open>
          <summary>Data</summary>
          <ul style={{ margin: '8px 0 0 20px' }}>
            <li>One year (2016) and 200 commercial buildings.</li>
            <li>6.5% of hours have no reading, and 84% of those missing hours sit in gaps longer than a week (from the dataset inspection).</li>
            <li>Anomaly labels are human annotations and are imperfect.</li>
            <li>The license of the dataset is unverified. See the data credit below.</li>
          </ul>
        </details>
        <details open>
          <summary>Models</summary>
          <ul style={{ margin: '8px 0 0 20px' }}>
            <li>Energy-TSPulse scores whole 512-hour windows, so it cannot say which hour is anomalous. The Lab page shows how it compares at hour level and at block level.</li>
            <li>Energy-TSPulse applies random masking when it runs. Averaging five fixed seeds makes it repeatable, but scores are not independent of that choice.</li>
          </ul>
        </details>
        <details open>
          <summary>Evaluation</summary>
          <ul style={{ margin: '8px 0 0 20px' }}>
            <li>{f ? f.n_test_buildings : '...'} test buildings. One building moves a win rate by about {f ? (100 / f.n_test_buildings).toFixed(1) : '...'} points, and we ran no significance tests.</li>
            <li>NRMSE here means RMSE divided by the building mean. Other work may define it differently, so those values may not be directly comparable.</li>
            <li>Anomaly results cover the scorable subset only (see above).</li>
          </ul>
        </details>
        <details open>
          <summary>Claims</summary>
          <ul style={{ margin: '8px 0 0 20px' }}>
            <li>This is a replay of held-out data. It is not live and makes no energy-savings claims.</li>
            <li>An alert describes an unusual pattern. It does not establish a physical cause.</li>
          </ul>
        </details>
      </Section>

      <Section id='credit' no='07' title='Data credit'>
        <div className='frame'>
          <span className='tag medium'>license unverified</span>
          <p style={{ marginTop: 12 }}>
            <strong>LEAD 1.0</strong> (Large-scale Energy Anomaly Detection), the 200-building training release also used in the Kaggle LEAD competition:
            year-long hourly electricity meter readings with anomaly annotations. Created by Pandarasamy Arjunan and Manoj Gulati.
            Source: github.com/samy101/lead-dataset.
          </p>
          <p style={{ marginTop: 12 }}>
            Gulati, M. and Arjunan, P. (2022). LEAD1.0: A Large-scale Annotated Dataset for Energy Anomaly Detection in Commercial Buildings. e-Energy ’22, ACM (arXiv:2203.17256).
            LEAD annotates data from the ASHRAE Great Energy Predictor III competition; see Miller et al. (2020), Scientific Data 7:368.
          </p>
          <p style={{ marginTop: 12 }}>
            The repository README states no license or citation requirement, and we found no license file. License, redistribution and attribution terms are unverified.
            All rights remain with the dataset authors. The site shows short excerpts for demonstration only.
          </p>
          <p className='muted' style={{ marginTop: 12 }}>
            Models: EnergyFM Energy-TTM and Energy-TSPulse (Apache-2.0 per their Hugging Face pages). Built with React, Vite, Apache ECharts and GSAP. Fonts: Space Grotesk and JetBrains Mono.
          </p>
        </div>
      </Section>
    </div>
  )
}