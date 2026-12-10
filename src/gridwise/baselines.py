import numpy as np
from gridwise.splits import test_period_start, window_is_strict


def seasonal_naive(context, horizon=24, season=24):
    """Repeat the last `season` hours.
    season=24: same as yesterday. season=168: same as the same day last week."""
    last = np.asarray(context)[-season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last, reps)[:horizon]


def make_rows(s, origin, horizon=24, context=168):
    """Feature table (one row per forecast hour) for ONE forecast moment.
    Everything is divided by the building's recent average, so big and small buildings look alike."""
    values = s['values']
    ctx = values[origin - context:origin]
    scale = float(ctx.mean())
    if (not np.isfinite(scale)) or scale <= 0:
        return None, None
    mean24 = ctx[-24:].mean() / scale
    std168 = ctx.std() / scale
    rows = []
    for h in range(horizon):
        t = origin + h
        rows.append([
            values[t - 24] / scale, values[t - 48] / scale, values[t - 168] / scale,
            mean24, std168, s['hour'][t], s['dow'][t], h,
        ])
    return np.array(rows, dtype=float), scale


def train_xgb(series, train_ids, test_days, horizon=24, seed=42):
    # Train ONE global model on the TRAIN buildings, using only time BEFORE the test period.
    # Only strict windows are used: every context and target hour is a real observed reading.
    import xgboost as xgb
    xs, ys = [], []
    for bid in train_ids:
        s = series[bid]
        ts = s['ts']
        cutoff = test_period_start(ts, test_days)
        for i in range(168, len(ts) - horizon + 1):
            if s['hour'][i] != 0 or ts[i + horizon - 1] >= cutoff:
                continue
            if not window_is_strict(s['observed'], i, 168, horizon):
                continue
            X, scale = make_rows(s, i, horizon)
            if X is None:
                continue
            xs.append(X)
            ys.append(s['values'][i:i + horizon] / scale)
    X = np.vstack(xs)
    y = np.concatenate(ys)
    print('xgboost training rows:', len(y))
    model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1,
                             subsample=0.8, tree_method='hist', random_state=seed, n_jobs=-1)
    model.fit(X, y)
    return model


def predict_xgb(model, s, origin, horizon=24):
    X, scale = make_rows(s, origin, horizon)
    return model.predict(X) * scale