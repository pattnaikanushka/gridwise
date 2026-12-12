import numpy as np
from gridwise.anomaly import seasonal_baseline

SUMMARY_TEXT = {
    'overnight_high': 'Overnight consumption is higher than the usual pattern for this building.',
    'weekend_uplift': 'Weekend consumption is higher than the usual pattern for this building.',
    'isolated_spike': 'A short spike stands out from the usual pattern for this building.',
    'flat_or_zero_run': 'The readings stay flat or at zero for several hours, which is unusual.',
    'unusually_low': 'Consumption is much lower than the usual pattern for this building.',
    'sustained_shift': 'Consumption stays above or below the usual level for a day or more.',
    'unusual_pattern': 'The pattern differs from this building recent history.',
}

SUGGESTIONS = {
    'overnight_high': ['Check HVAC and equipment operating schedules for overnight hours', 'Look for equipment left running outside operating hours', 'Verify the meter readings'],
    'weekend_uplift': ['Check weekend scheduling and any events in the building', 'Look for equipment left on after the working week', 'Verify the meter readings'],
    'isolated_spike': ['Check what was switched on at that time', 'Look for equipment start-up or testing', 'Verify the meter reading for that hour'],
    'flat_or_zero_run': ['Check whether the meter or data logger was offline or stuck', 'Compare with the data collection logs', 'Verify the meter readings'],
    'unusually_low': ['Check for planned closures or holidays', 'Check whether the meter or data logger was offline', 'Verify the meter readings'],
    'sustained_shift': ['Compare operating schedules before and after the change', 'Check whether equipment or occupancy changed', 'Verify the meter readings'],
    'unusual_pattern': ['Review the hourly readings around this period', 'Compare with similar buildings', 'Verify the meter readings'],
}


def merge_events(flag, max_gap=3):
    """Join flagged hours that are close together into (start, end) stretches."""
    idx = np.where(flag)[0]
    events = []
    if len(idx) == 0:
        return events
    start = prev = idx[0]
    for j in idx[1:]:
        if j - prev > max_gap + 1:
            events.append((start, prev))
            start = j
        prev = j
    events.append((start, prev))
    return events


def classify(obs, exp, hours, dows):
    """Name the pattern using fixed rules. Returns (pattern, ratio observed/expected)."""
    n = len(obs)
    exp_ok = np.isfinite(exp).any()
    exp_mean = float(np.nanmean(exp)) if exp_ok else float('nan')
    obs_mean = float(np.nanmean(obs))
    ratio = obs_mean / exp_mean if np.isfinite(exp_mean) and exp_mean > 0 else float('nan')
    night_share = float(np.mean(hours <= 5))
    weekend_share = float(np.mean(dows >= 5))
    ok = np.isfinite(ratio)
    if n >= 6 and (np.nanmax(obs) - np.nanmin(obs)) < 1e-6:
        return 'flat_or_zero_run', ratio
    if ok and ratio < 0.5:
        return 'unusually_low', ratio
    if ok and ratio > 1.3 and night_share >= 0.7:
        return 'overnight_high', ratio
    if ok and ratio > 1.3 and weekend_share == 1.0:
        return 'weekend_uplift', ratio
    if n <= 3 and ok and ratio > 1.5:
        return 'isolated_spike', ratio
    if n >= 24 and ok and abs(ratio - 1) > 0.3:
        return 'sustained_shift', ratio
    return 'unusual_pattern', ratio


def severity(n_agree):
    if n_agree >= 3:
        return 'high'
    if n_agree == 2:
        return 'medium'
    return 'low'


def build_events(s, flags_by_method, max_gap=3, event_methods=None):
    """flags_by_method: method name -> boolean array, True where that detector flagged the hour."""
    names = list(flags_by_method)
    stack = np.vstack([np.asarray(flags_by_method[m], dtype=bool) for m in names])
    use = [k for k, m in enumerate(names) if event_methods is None or m in event_methods]
    med, _ = seasonal_baseline(s['values'])
    events = []
    for a, b in merge_events(stack[use].any(axis=0), max_gap):
        sl = slice(a, b + 1)
        obs, exp = s['values'][sl], med[sl]
        kind, ratio = classify(obs, exp, s['hour'][sl], s['dow'][sl])
        fired = [m for k, m in enumerate(names) if stack[k, sl].any()]
        obs_mean = round(float(np.nanmean(obs)), 2)
        exp_mean = round(float(np.nanmean(exp)), 2) if np.isfinite(exp).any() else None
        text = SUMMARY_TEXT[kind] + ' Observed about ' + str(obs_mean) + ' kWh'
        if exp_mean is not None:
            text += ' against about ' + str(exp_mean) + ' kWh expected from the previous weeks'
        text += '. ' + str(len(fired)) + ' of ' + str(len(names)) + ' detectors flagged this period. Cause not determined.'
        events.append({
            'start': str(s['ts'][a]), 'end': str(s['ts'][b]),
            'start_idx': int(a), 'end_idx': int(b), 'hours': int(b - a + 1),
            'observed_mean_kwh': obs_mean, 'expected_mean_kwh': exp_mean,
            'ratio_to_expected': round(float(ratio), 2) if np.isfinite(ratio) else None,
            'detectors_fired': fired, 'n_agree': len(fired),
            'severity': severity(len(fired)), 'pattern': kind,
            'matches_dataset_label': bool(s['label'][sl].any()),
            'cause_status': 'not_determined',
            'summary': text, 'suggested_checks': SUGGESTIONS[kind],
        })
    return events