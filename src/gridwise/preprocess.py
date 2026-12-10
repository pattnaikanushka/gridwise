import numpy as np
import pandas as pd



def fill_short_gaps(s, max_gap):
    """Fill missing values only when the missing stretch is max_gap hours or shorter."""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform('sum')

    interp = s.interpolate(method='linear', limit_area='inside')
    short = isna & (run_len <= max_gap) & interp.notna()

    out = s.copy()
    out[short] = interp[short]

    return out, short



def to_hourly_grid(df, max_gap_fill=3):
    """Give every building a complete hourly timeline. Short gaps are filled and marked."""
    parts = []
    for bid, g in df.groupby('building_id'):
        g = g.set_index('timestamp').sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq='h')
        g = g.reindex(full)
        kwh, short = fill_short_gaps(g['kwh'], max_gap_fill)
        out = pd.DataFrame({'building_id': bid, 'kwh': kwh, 'imputed': short})
        if 'label' in g.columns:
            out['label'] = g['label'].fillna(0).astype(int)
        else:
            out['label'] = 0
        out.index.name = 'timestamp'
        parts.append(out.reset_index())
    return pd.concat(parts, ignore_index=True)


def build_series(df):
    """Turn the table into a dict: building id -> arrays we can slice fast.
    'observed' is True only where the source file had a real reading.
    'imputed' marks hours filled by the short-gap rule.
    Filled and missing hours are never real observations."""
    series = {}
    for bid, g in df.groupby('building_id'):
        g = g.sort_values('timestamp')
        ts = pd.DatetimeIndex(g['timestamp'])
        imputed = g['imputed'].to_numpy(dtype=bool)
        kwh = g['kwh'].to_numpy(dtype=float)
        series[bid] = {
            'ts': ts,
            'values': kwh,
            'label': g['label'].to_numpy(dtype=int),
            'imputed': imputed,
            'observed': np.isfinite(kwh) & ~imputed,
            'hour': ts.hour.to_numpy(),
            'dow': ts.dayofweek.to_numpy(),
        }
    return series