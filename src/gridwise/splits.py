import numpy as np
import pandas as pd


def split_buildings(building_ids, train_fraction=0.7, seed=42):
    """Randomly (but repeatably) split building ids into train and test lists."""
    ids = sorted(set(building_ids))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    shuffled = [ids[i] for i in order]
    n_train = int(len(shuffled) * train_fraction)
    return sorted(shuffled[:n_train]), sorted(shuffled[n_train:])


def test_period_start(ts, test_days):
    """The moment the test period begins for one building."""
    return ts[-1] - pd.Timedelta(days=test_days)


def make_origins(ts, test_days=90, context=168, horizon=24):
    """Row numbers of daily 00:00 moments inside the test period.
    At each one we forecast the next `horizon` hours from the past `context` hours."""
    start = test_period_start(ts, test_days)
    hours = ts.hour.to_numpy()
    out = []
    for i in range(context, len(ts) - horizon + 1):
        if hours[i] == 0 and ts[i] >= start:
            out.append(i)
    return out
def window_is_strict(observed, i, context=168, horizon=24):
    # True only if all `context` hours before i and all `horizon` hours from i
    # are real observed readings (not missing, not filled).
    return bool(observed[i - context:i + horizon].all())