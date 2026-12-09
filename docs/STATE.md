# STATE

## Done
- Project repository skeleton created.
- Energy-TTM zero-shot smoke test successfully executed on a sample building.
- Energy-TTM model import verified successfully in Google Colab.
- Gate A passed: Energy-TTM zero-shot execution confirmed.
- LEAD 1.0 small dataset downloaded and extracted in Google Colab.

## In progress
- Inspect LEAD 1.0 dataset schema and prepare the main benchmark.

## Decisions
- Use LEAD 1.0 as the primary dataset.
- Use a building-level 70/30 split with seed 42.
- Forecasting context: 168 hours; prediction horizon: 24 hours.
- Run foundation models in Google Colab, not locally on the Mac.

## Known issues
- The initial Energy-TTM smoke test used a sample building, not the final LEAD 1.0 benchmark.
- LEAD 1.0 dataset schema inspection is pending.
- Google Colab initially had a broken torchvision installation; removing torchvision restored the Energy-TTM import.
