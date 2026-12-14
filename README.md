# GridWise

**Predict energy. Detect anomalies. Understand consumption. Make smarter decisions.**

GridWise is a solo student project for the ML Empowerment Build Challenge 4.0. It is an honest benchmark of two pretrained energy foundation models (EnergyFM: Energy-TTM and Energy-TSPulse) against simple and classical baselines on held-out buildings, turned into an investigation tool: it forecasts the next 24 hours of building electricity use, flags unusual consumption, and writes evidence cards that say what looks unusual and what to check, never what caused it.

- **Live site:** https://heartfelt-kitten-4a791d.netlify.app
- **Video:** [add video link here]
- **Status:** a replay of held-out data. It is not live, not deployed in any building, and it makes no energy-savings claims.

<!-- Add screenshots to docs/screenshots/ and uncomment:
![Investigation desk](docs/screenshots/desk.png)
![Lab page](docs/screenshots/lab.png)
-->

## Results

All numbers below come from `results/metrics.json`, produced by the scripts in this repository. They describe 60 held-out test buildings, never used to train a model or choose a threshold. With 60 buildings, one building moves a win rate by about 1.7 points, and we ran no significance tests.

### Forecasting: next 24 hours from the previous 168 hours

A forecast counts only if all 168 context hours and all 24 target hours are real readings (strict windows: 19 to 90 windows per building, median 79, 4,447 in total). Median across buildings, all windows:

| Method | Median MAE (IQR) | Median RMSE | Median NRMSE | Beats last-week baseline |
|---|---|---|---|---|
| Same as last week | 13.32 (8.68 to 25.60) | 21.81 | 0.194 | baseline |
| Same as yesterday | 13.85 (8.73 to 23.22) | 22.70 | 0.187 | 26 of 60 buildings (43%) |
| Energy-TTM, zero-shot | 10.43 (6.48 to 20.47) | 15.81 | 0.137 | 50 of 60 buildings (83%) |
| XGBoost, trained on 140 buildings | 9.93 (6.65 to 19.40) | 15.01 | 0.137 | 55 of 60 buildings (92%) |

On the 'clean' scope (windows with no labelled anomaly) the picture is the same: median MAE is 12.82 for last week, 10.32 for Energy-TTM and 9.76 for XGBoost. Used with no training on our data, Energy-TTM comes close to a model trained on 140 buildings, but XGBoost is slightly ahead on MAE and RMSE. We do not claim that the foundation model beats it. See the overlap note under Limitations.

### Anomaly detection, hour by hour

Judged against the human labels on 371,266 scored hours, of which 7,503 (2.02%) are labelled anomalous. A detector with no skill would score an AUPRC of about 0.020. Thresholds are the best-F1 cut-offs on the training buildings.

| Detector | Precision | Recall | F1 | AUPRC | Event recall | Hours flagged |
|---|---|---|---|---|---|---|
| Seasonal z-score | 0.240 | 0.350 | 0.285 | 0.153 | 46% | 2.9% |
| Energy-TTM forecast residual | 0.249 | 0.254 | 0.252 | 0.141 | 38% | 2.1% |
| Isolation Forest | 0.082 | 0.321 | 0.131 | 0.052 | 37% | 7.9% |
| Energy-TSPulse, zero-shot | 0.047 | 0.346 | 0.083 | 0.037 | 30% | 14.9% |

Only the hours that all four detectors could score are evaluated (real readings, after a 4-week warm-up, with a clean 168-hour history for the TTM residual). That leaves out many labelled anomalies, which cluster around outages.

### Supplementary: 512-hour blocks, the native resolution of Energy-TSPulse

Energy-TSPulse scores whole 512-hour windows, so the table above grades it on something it cannot do. This table judges all four detectors per 512-hour block instead (984 test blocks, 458 anomalous).

**Read it with care:** 46.5% of the blocks are anomalous, so a detector that flagged every block would get precision 0.47, recall 1.00 and F1 0.64, higher than every F1 below. Compare AUPRC with 0.465, not F1 with zero.

| Detector | Precision | Recall | F1 | AUPRC | AUPRC vs no skill |
|---|---|---|---|---|---|
| Energy-TSPulse | 0.758 | 0.328 | 0.457 | 0.682 | 1.46x |
| Energy-TTM forecast residual | 0.681 | 0.284 | 0.401 | 0.599 | 1.29x |
| Seasonal z-score | 0.579 | 0.249 | 0.348 | 0.539 | 1.16x |
| Isolation Forest | 0.465 | 0.190 | 0.270 | 0.516 | 1.11x |

What this supports: Energy-TSPulse is the weakest of the four at hour level and ranks first on AUPRC at its native block resolution, with only moderate lift over no skill.

## What the site does

A static React site that reads the exported results. It does not run the models.

- **Landing:** headline results from `metrics.json`.
- **Desk:** buildings ranked by high-severity alerts, an evidence card for each flagged period, and an interactive chart with zoom.
- **Replay:** scrub through the daily forecasts of a held-out building and compare each method with what happened. It is a replay of held-out data, not a live feed.
- **Lab:** every metric table above, with the limits stated openly.
- **Method:** how every detector and forecaster works, the leakage notes, the limitations and the data credit.

**Evidence cards.** Flagged periods are created only by the three hour-level detectors (z-score, Isolation Forest, TTM residual). Energy-TSPulse can only corroborate a period it overlaps, because it flags 512-hour blocks. Severity is the number of detectors that agree (three or more is high, two is medium, one is low). The text comes from fixed rules. Each card carries `cause_status: not_determined` and a fixed list of things to check. There is no generated text.

## Architecture

```
data (LEAD CSV) -> scripts/make_processed.py -> hourly grid with observed/imputed flags
   -> scripts/run_forecast.py  -> results/metrics.json (forecast)
   -> scripts/run_anomaly.py   -> results/metrics.json (anomaly, anomaly_blocks)
   -> scripts/export_web.py    -> web/public/data/*.json
   -> web/ (React + Vite + TypeScript)  -> static site
```

```
configs/config.yaml        settings (seed, windows, columns)
scripts/                   make_processed, run_forecast, run_anomaly, export_web
src/gridwise/              config, io, preprocess, splits, metrics, baselines,
                           ttm, anomaly, evidence
tests/                     data pipeline, detectors, evidence cards, site checks
results/                   metrics.json, environment.txt
web/                       the website; web/public/data holds the exported results
```

## Method in brief

- **Data:** LEAD 1.0 small training release. 200 commercial-building electricity meters, hourly, 2016, with human anomaly labels (1,749,494 rows). 6.5% of building-hours have no reading, and the 84% of those that sit in gaps longer than a week are never filled. Gaps of up to 3 hours are linearly filled and flagged (4,003 hours); filled hours are never scored. 25 zero readings in 4 buildings are kept as real readings.
- **Split:** buildings are split 70/30 at random with seed 42 (140 train, 60 test). Forecasts are made every day at 00:00 over the last 90 days of each test building.
- **Strict rule:** for every forecasting method, in training and testing, all 168 context hours and all 24 target hours must be real readings.
- **Forecasters:** Energy-TTM (pretrained, no fine-tuning, input scaled by its mean), XGBoost (one global model trained on the training buildings, only on time before their test period), same as yesterday, same as last week.
- **Detectors:** a seasonal robust z-score (same hour of week, previous 4 weeks), Isolation Forest (trained without labels on training buildings), the Energy-TTM forecast residual, and Energy-TSPulse (non-overlapping 512-hour windows, time error plus 0.5 times the FFT error, revision `512-comm`).
- **Labels are used only to choose each alert threshold on the training buildings.**
- **Energy-TSPulse applies random masking when it runs.** We average five fixed seeds (0 to 4) so that results repeat exactly.
- **Metrics:** MAE and RMSE in kWh. NRMSE is RMSE divided by the mean of the real values (our own definition; papers may define it differently). Win rate is the share of test buildings where a method's MAE is lower than same-as-last-week.

## Limitations

- **Replay, not deployment.** No live data, no savings claims. An alert says that a pattern is unusual. It never says why.
- **Pretraining overlap is likely.** LEAD annotates the ASHRAE Great Energy Predictor III data, and EnergyBench, the corpus the EnergyFM models were trained on, includes BDG-2, which comes from the same competition data. We have not matched buildings one by one, but substantial overlap is likely. That would favour Energy-TTM and Energy-TSPulse. Do not read our Energy-TTM figures as performance on unseen data.
- **Leakage notes.** Several scores use whole-series statistics (building medians, the median residual, and the series mean and standard deviation for Energy-TSPulse). These include values from the period being evaluated, so the evaluation is not completely leakage-free. The file has no site identifier, so buildings from the same site may fall on both sides of the random split.
- **Scorable subset only.** Anomaly results cover the hours that every detector could score.
- **Small sample.** 60 test buildings, one year, no significance tests, no confidence intervals.
- **Labels** are human annotations and are imperfect.

## Data credit and license

LEAD 1.0 (Large-scale Energy Anomaly Detection), the 200-building training release also used in the Kaggle LEAD competition. Created by Pandarasamy Arjunan and Manoj Gulati. Source: https://github.com/samy101/lead-dataset

- Gulati, M. and Arjunan, P. (2022). *LEAD1.0: A Large-scale Annotated Dataset for Energy Anomaly Detection in Commercial Buildings.* e-Energy '22, ACM. arXiv:2203.17256.
- LEAD annotates data from the ASHRAE Great Energy Predictor III competition. See Miller et al. (2020), *Scientific Data* 7:368.

**License status: unverified.** The dataset repository's README states no license or citation requirement, and we found no license file. License, redistribution and attribution terms are unverified, and all rights remain with the dataset authors. The raw CSV is not in this repository. `web/public/data` contains short excerpts (hourly readings, labels and results for 14 of the 200 buildings) for demonstration only.

## Reproduce

1. Download `data/lead1.0-small.zip` from the dataset repository above, unzip it, and place the CSV at `data/raw/lead1.0-small.csv`.
2. Install the Python packages. On a laptop, `pip install -r requirements.txt` is enough for the pipeline and tests. The models were run in Google Colab, which needs the exact packages in `results/environment.txt`:

```
pip uninstall -y torchvision
pip install 'granite-tsfm[notebooks] @ git+https://github.com/ibm-granite/granite-tsfm.git@4033eaee2c5548016bdb7b19f4ab60e4e0971532' xgboost pyarrow pyyaml
```

3. Run the pipeline from the repository root:

```
python scripts/make_processed.py
python scripts/run_forecast.py
python scripts/run_anomaly.py
python scripts/export_web.py
```

4. Run the tests with `pytest` (21 tests), then build the site:

```
cd web
npm install
npm run build
```

Recorded environment: Python 3.13, numpy 2.4.6, pandas 3.1.2, torch 2.11.0, transformers 5.24.1, scikit-learn 1.6.1, xgboost 3.4.1. Energy-TSPulse results depend on package versions; we recorded the ones we used.

## Credits

- EnergyFM models Energy-TTM and Energy-TSPulse (Apache-2.0 per their Hugging Face pages) and IBM granite-tsfm.
- LEAD 1.0 (see above), and the ASHRAE Great Energy Predictor III data.
- React, Vite, Apache ECharts and GSAP. Fonts: Space Grotesk and JetBrains Mono.
