# STATE

## Done
- Project repository skeleton created.
- Energy-TTM zero-shot smoke test successfully executed on a sample building.
- Energy-TTM model import verified successfully in Google Colab.
- Gate A passed: Energy-TTM zero-shot execution confirmed.
- LEAD 1.0 small dataset downloaded and extracted in Google Colab.
- Step 8b done: Energy-TSPulse zero-shot anomaly scores implemented from the EnergyFM zero-shot anomaly notebook recipe (512-hour windows, time error + 0.5 * FFT error). Anomaly benchmark rerun with all four methods: zscore, iforest, ttm_residual, tspulse.

## In progress
- Interpret the anomaly comparison; decide whether to keep TSPulse as-is, try the 512-res revision, or drop it.

## Decisions
- Use LEAD 1.0 as the primary dataset.
- Use a building-level 70/30 split with seed 42.
- Forecasting context: 168 hours; prediction horizon: 24 hours.
- Run foundation models in Google Colab, not locally on the Mac.

## Known issues
- The initial Energy-TTM smoke test used a sample building, not the final LEAD 1.0 benchmark.
- LEAD 1.0 dataset schema inspection is pending.
- Google Colab initially had a broken torchvision installation; removing torchvision restored the Energy-TTM import.
- TSPulse zero-shot scores are much weaker than the other methods (F1 0.071, AUPRC 0.037 vs 0.285/0.153 for zscore); its window-level recipe may not suit hour-level scoring.
