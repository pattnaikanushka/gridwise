import sys
sys.path.insert(0, 'src')
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from gridwise.config import load_config
from gridwise.preprocess import build_series
from gridwise.splits import split_buildings
from gridwise.metrics import best_threshold, event_recall
from gridwise import anomaly as A
from gridwise.ttm import EnergyTTM

cfg = load_config()
res = Path(cfg['paths']['results'])
(res / 'anomaly_scores').mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(Path(cfg['paths']['processed']) / 'hourly.parquet')
series = build_series(df)
train_ids, test_ids = split_buildings(list(series.keys()), cfg['train_building_fraction'], cfg['seed'])
all_ids = train_ids + test_ids

print('fitting isolation forest on train buildings...')
clf = A.fit_iforest(series, train_ids, cfg['seed'])
ttm = EnergyTTM()

scores = {'zscore': {}, 'iforest': {}, 'ttm_residual': {}, 'tspulse': {}}
for n, bid in enumerate(all_ids):
    s = series[bid]
    scores['zscore'][bid] = A.seasonal_zscore(s['values'])
    scores['iforest'][bid] = A.iforest_scores(clf, s)
    scores['ttm_residual'][bid] = A.ttm_residual_scores(s, ttm)
    t = A.tspulse_scores(s)
    if t is not None:
        scores['tspulse'][bid] = t
    if n % 50 == 0:
        print('scored', n, 'of', len(all_ids))

methods = [m for m in scores if len(scores[m]) > 0]
print('methods with scores:', methods)

# Only judge hours where EVERY method has a score, so the comparison is fair.
valid = {}
for bid in all_ids:
    m = series[bid]['observed'].copy()
    for name in methods:
        sc = scores[name].get(bid)
        m &= np.isfinite(sc) if sc is not None else False
    valid[bid] = m

def pooled(name, ids):
    xs, ys = [], []
    for bid in ids:
        m = valid[bid]
        if m.any():
            xs.append(scores[name][bid][m])
            ys.append(series[bid]['label'][m])
    return np.concatenate(xs), np.concatenate(ys)


out = {}
for name in methods:
    x_tr, y_tr = pooled(name, train_ids)
    th = best_threshold(x_tr, y_tr)            # chosen on TRAIN buildings only
    x_te, y_te = pooled(name, test_ids)
    flags = x_te > th
    hits = events = 0
    for bid in test_ids:
        m = valid[bid]
        if m.any():
            h, e = event_recall(series[bid]['label'][m], scores[name][bid][m] > th)
            hits += h
            events += e
    out[name] = {
        'threshold': float(th),
        'precision': float(precision_score(y_te, flags, zero_division=0)),
        'recall': float(recall_score(y_te, flags, zero_division=0)),
        'f1': float(f1_score(y_te, flags, zero_division=0)),
        'auprc': float(average_precision_score(y_te, x_te)),
        'event_recall': float(hits / events) if events else None,
        'n_events': int(events),
        'flag_rate': float(flags.mean()),
    }
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[name].items()})

for bid in test_ids:
    arrays = {name: scores[name][bid] for name in methods}
    np.savez_compressed(res / 'anomaly_scores' / (bid + '.npz'), label=series[bid]['label'], **arrays)

_, y_all = pooled(methods[0], test_ids)
path = res / 'metrics.json'
metrics = json.load(open(path)) if path.exists() else {}
metrics['anomaly'] = {
    'n_test_buildings': len(test_ids),
    'warmup_hours': A.WARMUP,
    'test_anomaly_rate': float(y_all.mean()),
    'methods': out,'n_scored_hours': int(len(y_all)),
    'n_anomalous_scored_hours': int(y_all.sum()),
}
json.dump(metrics, open(path, 'w'), indent=2)
print('saved metrics.json')
# ---- Supplementary: window-level evaluation (512-hour blocks, as in the EnergyFM notebook) ----
BLOCK = 512


def block_table(ids, name):
    scores_b, labels_b = [], []
    for bid in ids:
        m = valid[bid]
        sc = scores[name][bid]
        lab = series[bid]['label']
        for i in range(0, len(m), BLOCK):
            mm = m[i:i + BLOCK]
            if mm.any():
                scores_b.append(float(sc[i:i + BLOCK][mm].max()))
                labels_b.append(int(lab[i:i + BLOCK][mm].any()))
    return np.array(scores_b), np.array(labels_b)


block_out = {}
for name in methods:
    x_tr, y_tr = block_table(train_ids, name)
    th_b = best_threshold(x_tr, y_tr)
    x_te, y_te = block_table(test_ids, name)
    flags_b = x_te > th_b
    block_out[name] = {
        'threshold': float(th_b),
        'precision': float(precision_score(y_te, flags_b, zero_division=0)),
        'recall': float(recall_score(y_te, flags_b, zero_division=0)),
        'f1': float(f1_score(y_te, flags_b, zero_division=0)),
        'auprc': float(average_precision_score(y_te, x_te)),
    }
    print('blocks', name, {k: round(v, 3) for k, v in block_out[name].items()})
print('test blocks:', len(y_te), '| anomalous blocks:', int(y_te.sum()), '| train blocks:', len(y_tr))
metrics = json.load(open(path))
metrics['anomaly_blocks'] = {
    'block_hours': BLOCK, 'n_test_blocks': int(len(y_te)), 'n_anomalous_test_blocks': int(y_te.sum()),
    'note': 'Supplementary. A block is anomalous if any scored hour in it is labelled anomalous. Block score is the highest score among scored hours. Thresholds chosen on train buildings only.',
    'methods': block_out,
}
json.dump(metrics, open(path, 'w'), indent=2)
print('saved block metrics')