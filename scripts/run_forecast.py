import sys
sys.path.insert(0, 'src')
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gridwise.config import load_config
from gridwise.preprocess import build_series
from gridwise.splits import split_buildings, make_origins, window_is_strict
from gridwise.baselines import seasonal_naive, train_xgb, predict_xgb
from gridwise.metrics import mae, rmse, nrmse
from gridwise.ttm import EnergyTTM

cfg = load_config()
C, H = cfg['context'], cfg['horizon']
res = Path(cfg['paths']['results'])
(res / 'forecasts').mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(Path(cfg['paths']['processed']) / 'hourly.parquet')
series = build_series(df)
train_ids, test_ids = split_buildings(list(series.keys()), cfg['train_building_fraction'], cfg['seed'])
print(len(train_ids), 'train buildings,', len(test_ids), 'test buildings')

xgb_model = train_xgb(series, train_ids, cfg['test_days'], H, cfg['seed'])
ttm = EnergyTTM()

rows, evaluated, skipped, windows = [], [], [], {}
for n, bid in enumerate(test_ids):
    s = series[bid]
    ctxs, actual, keep, anom = [], [], [], []
    for i in make_origins(s['ts'], cfg['test_days'], C, H):
        if not window_is_strict(s['observed'], i, C, H):
            continue
        ctx = s['values'][i - C:i]
        if ctx.mean() <= 0:
            continue
        ctxs.append(ctx)
        actual.append(s['values'][i:i + H])
        keep.append(i)
        anom.append(bool(s['label'][i:i + H].any()))
    if len(keep) < 10:
        skipped.append(bid)
        continue
    evaluated.append(bid)
    windows[bid] = len(keep)
    ctxs, actual, anom = np.array(ctxs), np.array(actual), np.array(anom)
    preds = {
        'naive24': np.array([seasonal_naive(c, H, 24) for c in ctxs]),
        'naive168': np.array([seasonal_naive(c, H, 168) for c in ctxs]),
        'xgb': np.array([predict_xgb(xgb_model, s, i, H) for i in keep]),
        'ttm': ttm.predict_batch(ctxs),
    }
    for scope, mask in [('all', np.ones(len(keep), dtype=bool)), ('clean', ~anom)]:
        if mask.sum() < 5:
            continue
        for name, p in preds.items():
            rows.append({'building_id': bid, 'scope': scope, 'method': name,
                         'mae': mae(actual[mask], p[mask]),
                         'rmse': rmse(actual[mask], p[mask]),
                         'nrmse': nrmse(actual[mask], p[mask])})
    origin_ns = s['ts'][keep].to_numpy().astype('datetime64[ns]').astype('int64')
    np.savez_compressed(res / 'forecasts' / (bid + '.npz'), origin_ns=origin_ns,
                        actual=actual, anom=anom, **preds)
    if n % 20 == 0:
        print('done', n, 'of', len(test_ids))

wl = list(windows.values())
print('evaluated', len(evaluated), 'of', len(test_ids), 'test buildings | excluded:', skipped)
print('strict windows per building min/median/max:', min(wl), float(np.median(wl)), max(wl))

per = pd.DataFrame(rows)
per.to_csv(res / 'forecast_per_building.csv', index=False)

summary = {}
for scope in ['all', 'clean']:
    d = per[per['scope'] == scope]
    base = d[d['method'] == 'naive168'].set_index('building_id')['mae']
    out = {}
    for m in sorted(d['method'].unique()):
        x = d[d['method'] == m].set_index('building_id')
        out[m] = {
            'n_buildings': int(len(x)),
            'mae_median': float(x['mae'].median()),
            'mae_q25': float(x['mae'].quantile(0.25)),
            'mae_q75': float(x['mae'].quantile(0.75)),
            'rmse_median': float(x['rmse'].median()),
            'nrmse_median': float(x['nrmse'].median()),
            'win_rate_vs_naive168': float((x['mae'] < base.reindex(x.index)).mean()),
        }
    summary[scope] = out

path = res / 'metrics.json'
metrics = json.load(open(path)) if path.exists() else {}
metrics['forecast'] = {
    'n_train_buildings': len(train_ids),
    'n_test_buildings_in_split': len(test_ids),
    'n_test_buildings': len(evaluated),
    'excluded_test_buildings': skipped,
    'window_rule': 'strict: all 168 context hours and all 24 target hours are real observed readings',
    'windows_per_building': {'min': int(min(wl)), 'median': float(np.median(wl)), 'max': int(max(wl)), 'total': int(sum(wl))},
    'context_hours': C, 'horizon_hours': H, 'test_days': cfg['test_days'],
    'seed': cfg['seed'],
    'results': summary,
}
json.dump(metrics, open(path, 'w'), indent=2)
print(json.dumps(summary['all'], indent=2))