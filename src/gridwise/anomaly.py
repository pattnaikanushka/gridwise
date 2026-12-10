import warnings
import numpy as np
import pandas as pd

WARMUP = 672  # 4 weeks. Scores before this are ignored by every method.


def seasonal_baseline(values, weeks=4):
    """For each hour: the middle value (median) and spread (MAD) of the same hour-of-week
    in the previous weeks. Uses only the past, never the future."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    lags = np.full((weeks, n), np.nan)
    for k in range(1, weeks + 1):
        lags[k - 1, k * 168:] = v[:n - k * 168]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        med = np.nanmedian(lags, axis=0)
        mad = np.nanmedian(np.abs(lags - med), axis=0)
    return med, mad


def seasonal_zscore(values, weeks=4):
    """How unusual is each hour compared with the building's own recent history?"""
    v = np.asarray(values, dtype=float)
    med, mad = seasonal_baseline(v, weeks)
    level = np.nanmedian(v)
    floor = 0.05 * level if level > 0 else 1e-3
    score = np.abs(v - med) / (1.4826 * mad + floor)
    score[:WARMUP] = np.nan
    return score


def iforest_features(s):
    """Simple features for each hour. Values are divided by the building's typical level
    (no labels are used for this)."""
    v = pd.Series(s['values'])
    med = v.median()
    if not np.isfinite(med) or med <= 0:
        med = v.mean() if v.mean() > 0 else 1.0
    x = v / med
    return pd.DataFrame({
        'x': x,
        'd24': x - x.shift(24),
        'd168': x - x.shift(168),
        'r24': x.rolling(24).mean(),
        's24': x.rolling(24).std(),
        'hour': s['hour'],
        'dow': s['dow'],
    })


def fit_iforest(series, train_ids, seed=42, max_rows=300000):
    from sklearn.ensemble import IsolationForest
    frames = [iforest_features(series[b]).iloc[WARMUP:].dropna() for b in train_ids]
    X = pd.concat(frames, ignore_index=True)
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    clf = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1)
    clf.fit(X.to_numpy())
    return clf


def iforest_scores(clf, s):
    f = iforest_features(s)
    score = np.full(len(f), np.nan)
    ok = f.notna().all(axis=1).to_numpy()
    score[ok] = -clf.score_samples(f[ok].to_numpy())
    score[:WARMUP] = np.nan
    return score


def ttm_residual_scores(s, ttm, context=168, horizon=24):
    """Forecast every day with Energy-TTM. Score = how far reality was from the forecast."""
    values = s['values']
    n = len(values)
    score = np.full(n, np.nan)
    keep, ctxs = [], []
    for i in range(context, n - horizon + 1):
        if s['hour'][i] != 0:
            continue
        ctx = values[i - context:i]
        if not s['observed'][i - context:i].all() or ctx.mean() <= 0:
            continue
        keep.append(i)
        ctxs.append(ctx)
    if not keep:
        return score
    preds = ttm.predict_batch(np.array(ctxs))
    for k, i in enumerate(keep):
        score[i:i + horizon] = np.abs(values[i:i + horizon] - preds[k])
    scale = np.nanmedian(score)
    score = score / (scale + 1e-6)
    score[:WARMUP] = np.nan
    return score


def tspulse_scores(s):
    """TODO in Step 8b: copy the scoring recipe from the EnergyFM zero-shot anomaly notebook.
    Must return an array with one score per hour (same length as s['values']),
    NaN where there is no score. Until then it returns None and the method is skipped."""
    return None