import numpy as np
import pandas as pd
from gridwise.anomaly import seasonal_zscore
from gridwise.evidence import build_events, merge_events


def make_series(n_days=60):
    ts = pd.date_range('2020-01-06', periods=24 * n_days, freq='h')
    hour = ts.hour.to_numpy()
    v = 10 + 5 * np.sin(2 * np.pi * (hour - 6) / 24)
    return {'ts': ts, 'values': v.copy(), 'hour': hour, 'dow': ts.dayofweek.to_numpy(),
            'label': np.zeros(len(ts), dtype=int)}


def test_zscore_spots_a_spike():
    s = make_series()
    pos = 40 * 24 + 12
    s['values'][pos] += 30
    z = seasonal_zscore(s['values'])
    assert np.nanargmax(z) == pos


def test_overnight_pattern_is_found_and_text_is_careful():
    s = make_series()
    a = 40 * 24
    s['values'][a:a + 6] += 20
    flags = np.zeros(len(s['values']), dtype=bool)
    flags[a:a + 6] = True
    events = build_events(s, {'zscore': flags, 'iforest': flags, 'ttm_residual': flags})
    assert len(events) == 1
    e = events[0]
    assert e['pattern'] == 'overnight_high'
    assert e['severity'] == 'high'
    assert e['cause_status'] == 'not_determined'
    text = (e['summary'] + ' ' + ' '.join(e['suggested_checks'])).lower()
    assert 'because' not in text
    assert 'caused by' not in text


def test_nearby_flags_merge_into_one_event():
    flag = np.zeros(50, dtype=bool)
    flag[[5, 6, 8, 30]] = True
    assert merge_events(flag, max_gap=3) == [(5, 8), (30, 30)]
def test_block_level_detector_cannot_create_events():
    s = make_series()
    z = np.zeros(len(s['values']), dtype=bool)
    block = z.copy()
    block[1000:1512] = True
    assert build_events(s, {'zscore': z, 'tspulse': block}, event_methods=['zscore']) == []
    spike = z.copy()
    spike[1100:1103] = True
    ev = build_events(s, {'zscore': spike, 'tspulse': block}, event_methods=['zscore'])
    assert len(ev) == 1
    assert 'tspulse' in ev[0]['detectors_fired']