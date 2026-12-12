import sys
sys.path.insert(0, 'src')
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from gridwise.config import load_config
from gridwise.preprocess import build_series
from gridwise.splits import split_buildings
from gridwise import evidence as E

cfg = load_config()
res = Path(cfg['paths']['results'])
out = Path('web/public/data')
for sub in ['forecasts', 'anomalies', 'evidence']:
    (out / sub).mkdir(parents=True, exist_ok=True)

metrics = json.load(open(res / 'metrics.json'))
df = pd.read_parquet(Path(cfg['paths']['processed']) / 'hourly.parquet')
series = build_series(df)
_, test_ids = split_buildings(list(series.keys()), cfg['train_building_fraction'], cfg['seed'])

methods = list(metrics['anomaly']['methods'].keys())
thresholds = {m: metrics['anomaly']['methods'][m]['threshold'] for m in methods}


def clean(a, nd=2):
    return [None if not np.isfinite(x) else round(float(x), nd) for x in a]


events_by_building = {}
for bid in test_ids:
    f = res / 'anomaly_scores' / (bid + '.npz')
    if not f.exists():
        continue
    d = np.load(f)
    flags = {m: np.nan_to_num(d[m], nan=-1e9) > thresholds[m] for m in methods}
    events_by_building[bid] = E.build_events(series[bid], flags, event_methods=['zscore', 'iforest', 'ttm_residual'])

per = pd.read_csv(res / 'forecast_per_building.csv', dtype={'building_id': str})
piv = per[per['scope'] == 'all'].pivot(index='building_id', columns='method', values='mae')
gain = (1 - piv['ttm'] / piv['naive168']).dropna().sort_values()
n_high = {b: sum(e['severity'] == 'high' for e in ev) for b, ev in events_by_building.items()}

top_alerts = sorted(n_high, key=lambda b: -n_high[b])[:8]
showcase = []
for b in top_alerts + list(gain.index[-4:]) + list(gain.index[:4]):
    if b in events_by_building and b not in showcase:
        showcase.append(b)

buildings = []
for bid in showcase:
    s = series[bid]
    f = np.load(res / 'forecasts' / (bid + '.npz'))
    a = np.load(res / 'anomaly_scores' / (bid + '.npz'))
    resid = f['actual'] - f['ttm']
    q10, q90 = np.quantile(resid, [0.1, 0.9], axis=0)
    forecast = {
        'building_id': bid, 'start': str(s['ts'][0]), 'series': clean(s['values']),
        'origins': pd.to_datetime(f['origin_ns']).strftime('%Y-%m-%dT%H:%M').tolist(),
        'actual': np.round(f['actual'], 2).tolist(),
        'naive24': np.round(f['naive24'], 2).tolist(),
        'naive168': np.round(f['naive168'], 2).tolist(),
        'xgb': np.round(f['xgb'], 2).tolist(),
        'ttm': np.round(f['ttm'], 2).tolist(),
        'window_has_labelled_anomaly': f['anom'].tolist(),
        'band_note': 'Typical error range (10th to 90th percentile of this building forecast errors over the replay period). Not model uncertainty.',
        'band_q10': np.round(q10, 2).tolist(), 'band_q90': np.round(q90, 2).tolist(),
    }
    anomalies = {
        'building_id': bid, 'start': str(s['ts'][0]), 'labels': s['label'].tolist(),
        'scores': {m: clean(a[m]) for m in methods}, 'thresholds': thresholds,
    }
    json.dump(forecast, open(out / 'forecasts' / (bid + '.json'), 'w'), separators=(',', ':'))
    json.dump(anomalies, open(out / 'anomalies' / (bid + '.json'), 'w'), separators=(',', ':'))
    json.dump(events_by_building[bid], open(out / 'evidence' / (bid + '.json'), 'w'), separators=(',', ':'))
    buildings.append({
        'id': bid, 'n_events': len(events_by_building[bid]), 'n_high': n_high[bid],
        'mae_naive168': round(float(piv.loc[bid, 'naive168']), 3),
        'mae_ttm': round(float(piv.loc[bid, 'ttm']), 3),
        'ttm_gain_vs_naive168': round(float(gain.get(bid, float('nan'))), 3),
    })

json.dump(buildings, open(out / 'buildings.json', 'w'), separators=(',', ':'))
json.dump(metrics, open(out / 'metrics.json', 'w'), separators=(',', ':'))
per_building = piv.round(3).reset_index().to_dict(orient='records')
json.dump(per_building, open(out / 'per_building.json', 'w'), separators=(',', ':'))
try:
    commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode().strip()
except Exception:
    commit = 'unknown'
manifest = {
    'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    'git_commit': commit,
    'dataset': 'LEAD 1.0 (check license and credit on the Method page)',
    'models': ['EnergyFM/energy-ttm', 'EnergyFM/energy-tspulse'],
    'note': 'Replay of held-out data. Not live.',
    'showcase_buildings': showcase,
}
json.dump(manifest, open(out / 'manifest.json', 'w'), indent=2)

total = sum(p.stat().st_size for p in out.rglob('*.json'))
print('exported', len(showcase), 'buildings,', round(total / 1e6, 1), 'MB')
assert total < 15e6, 'export is too big, reduce the number of showcase buildings'