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


TSPULSE_CONTEXT = 512  # the Energy-TSPulse 512-comm recipe scores non-overlapping 512-hour windows.
TSPULSE_FFT_WEIGHT = 0.5  # from the EnergyFM zero-shot anomaly notebook.

_tspulse = None  # loaded model, shared by every building.


def _get_tspulse():
    """Load Energy-TSPulse once, then reuse it for every building."""
    global _tspulse
    if _tspulse is None:
        import torch
        from tsfm_public.models.tspulse.modeling_tspulse import TSPulseForReconstruction
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = TSPulseForReconstruction.from_pretrained(
            'EnergyFM/energy-tspulse', revision='512-comm', num_input_channels=1
        ).to(device)
        model.eval()
        _tspulse = (model, torch, device)
    return _tspulse


def _tspulse_window_scores(xn, fft_weight=TSPULSE_FFT_WEIGHT):
    """Score every 512-hour window of the normalized series: max squared
    reconstruction error in time, plus fft_weight times max squared error
    against the window's FFT picture. This is the scoring recipe of the
    EnergyFM zero-shot anomaly notebook."""
    model, torch, device = _get_tspulse()
    from tsfm_public.models.tspulse.modeling_tspulse import get_fft
    w = np.ascontiguousarray(xn.reshape(-1, TSPULSE_CONTEXT, 1), dtype=np.float32)
    t = torch.from_numpy(w).to(device)
    mask = torch.ones_like(t, dtype=torch.bool)
    with torch.no_grad():
        out = model(past_values=t, past_observed_mask=mask)
    rec = out.reconstruction_outputs
    se_time = ((rec - t) ** 2).amax(dim=(1, 2))
    fft_true, *_ = get_fft(t)
    se_freq = ((rec - fft_true) ** 2).amax(dim=(1, 2))
    return (se_time + fft_weight * se_freq).cpu().numpy()


def tspulse_scores(s):
    """Zero-shot anomaly scores with Energy-TSPulse, copying the EnergyFM
    zero-shot anomaly notebook recipe: fill missing hours with the median,
    z-normalize the series, cut it into non-overlapping 512-hour windows,
    reconstruct each window, score it by time error + 0.5 * frequency error.
    Every hour inherits the score of its window. Returns an array with one
    score per hour (same length as s['values']), NaN where there is no score
    (warmup, long gaps, or a series too short to score)."""
    v = np.asarray(s['values'], dtype=float)
    n = len(v)
    if n < TSPULSE_CONTEXT:
        return None
    # The notebook fills missing hours with the median before scoring.
    med = np.nanmedian(v)
    x = np.where(np.isfinite(v), v, med if np.isfinite(med) else 0.0)
    mu, sd = x.mean(), x.std()
    if sd < 1e-8:
        return None
    xn = (x - mu) / sd
    pad = (-n) % TSPULSE_CONTEXT
    if pad:
        xn = np.concatenate([xn, np.zeros(pad, dtype=np.float32)])
    win = _tspulse_window_scores(xn)
    score = np.repeat(win, TSPULSE_CONTEXT).astype(float)[:n]
    score[:WARMUP] = np.nan
    score[~np.isfinite(v)] = np.nan
    return score

_TSPULSE_MODEL = None
_TSPULSE_DEVICE = None
_TSPULSE_CONTEXT_LENGTH = 512


def _load_tspulse_model():
    global _TSPULSE_MODEL, _TSPULSE_DEVICE

    if _TSPULSE_MODEL is None:
        import torch
        from tsfm_public.models.tspulse.modeling_tspulse import (
            TSPulseForReconstruction,
            get_fft,
        )

        _TSPULSE_DEVICE = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        _TSPULSE_MODEL = TSPulseForReconstruction.from_pretrained(
            "EnergyFM/energy-tspulse",
            revision="512-comm",
            num_input_channels=1,
        ).to(_TSPULSE_DEVICE)

        _TSPULSE_MODEL.eval()

    return _TSPULSE_MODEL, _TSPULSE_DEVICE


def tspulse_scores(s):
    import torch

    values = np.asarray(s["values"], dtype=np.float32)

    if values.ndim != 1:
        raise ValueError("Expected a 1-D hourly series.")

    n = len(values)
    result = np.full(n, np.nan, dtype=np.float32)

    context_length = _TSPULSE_CONTEXT_LENGTH

    if n < context_length:
        return result

    finite = np.isfinite(values)

    if finite.sum() < 2:
        return result

    # Notebook normalization, adapted to ignore missing readings.
    mu = values[finite].mean()
    sd = values[finite].std()

    if sd < 1e-8:
        return result

    xn = (values - mu) / sd

    # Pad to a multiple of the context length.
    pad = (-n) % context_length

    if pad:
        xn = np.concatenate([
            xn,
            np.zeros(pad, dtype=np.float32)
        ])

    model, device = _load_tspulse_model()

    from tsfm_public.models.tspulse.modeling_tspulse import get_fft

    model.eval()

    for i in range(0, len(xn), context_length):
        end = min(i + context_length, n)

        # Do not score windows containing missing observations.
        if not finite[i:end].all():
            continue

        window = xn[i:i + context_length]

        t = torch.tensor(
            window, device=device
        ).view(1, context_length, 1)

        mask = torch.ones_like(t, dtype=torch.bool)

        with torch.no_grad():
            out = model(
                past_values=t,
                past_observed_mask=mask
            )

        # Time-domain reconstruction error.
        rec = out.reconstruction_outputs.view(-1).cpu().numpy()
        se_time = ((rec - window) ** 2).max()

        # Frequency-domain reconstruction error.
        fft_true, *_ = get_fft(t)
        fft_rec = out.reconstruction_outputs

        se_freq = ((fft_rec - fft_true) ** 2).max().item()

        score = se_time + 0.5 * se_freq

        # Expand window score to hourly scores.
        result[i:end] = score

    return result
