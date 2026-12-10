import numpy as np
import pandas as pd
from gridwise.preprocess import fill_short_gaps, to_hourly_grid, build_series
from gridwise.splits import split_buildings, make_origins, window_is_strict
from gridwise.metrics import mae, rmse, nrmse, event_recall
from gridwise.baselines import seasonal_naive


def test_split_has_no_overlap():
    train, test = split_buildings([str(i) for i in range(100)], 0.7, 1)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == 100


def test_split_is_repeatable():
    ids = [str(i) for i in range(50)]
    assert split_buildings(ids, 0.7, 5) == split_buildings(ids, 0.7, 5)


def test_short_gap_filled_long_gap_not():
    s = pd.Series([1.0, np.nan, 3.0, 4.0, np.nan, np.nan, np.nan, np.nan, 9.0])
    out, short = fill_short_gaps(s, 2)
    assert out[1] == 2.0
    assert out[4:8].isna().all()


def test_grid_is_complete():
    ts = pd.to_datetime(['2020-01-01 00:00', '2020-01-01 01:00', '2020-01-01 04:00'])
    df = pd.DataFrame({'building_id': 'a', 'timestamp': ts, 'kwh': [1.0, 2.0, 5.0], 'label': [0, 0, 1]})
    out = to_hourly_grid(df, max_gap_fill=3)
    assert len(out) == 5
    assert out['kwh'].notna().all()
    assert out['imputed'].sum() == 2


def test_seasonal_naive_is_perfect_on_a_repeating_pattern():
    day = np.arange(24, dtype=float)
    ctx = np.tile(day, 7)
    assert mae(day, seasonal_naive(ctx, 24, 24)) == 0.0
    assert mae(day, seasonal_naive(ctx, 24, 168)) == 0.0


def test_metrics_match_hand_calculation():
    y = np.array([10.0, 10.0])
    p = np.array([8.0, 12.0])
    assert mae(y, p) == 2.0
    assert rmse(y, p) == 2.0
    assert abs(nrmse(y, p) - 0.2) < 1e-9


def test_event_recall_counts_stretches():
    labels = np.array([0, 1, 1, 0, 0, 1, 0])
    flags = np.array([0, 0, 1, 0, 0, 0, 0])
    assert event_recall(labels, flags) == (1, 2)


def test_origins_are_midnight_and_have_room():
    ts = pd.date_range('2020-01-01', periods=24 * 200, freq='h')
    origins = make_origins(ts, 30, 168, 24)
    assert len(origins) > 0
    assert all(ts[i].hour == 0 for i in origins)
    assert all(i + 24 <= len(ts) for i in origins)
def test_observed_excludes_imputed_and_missing():
    ts = pd.to_datetime(['2020-01-01 00:00', '2020-01-01 01:00', '2020-01-01 04:00', '2020-01-01 10:00'])
    df = pd.DataFrame({'building_id': 'a', 'timestamp': ts, 'kwh': [1.0, 2.0, 5.0, 7.0], 'label': [0, 0, 1, 0]})
    s = build_series(to_hourly_grid(df, max_gap_fill=3))['a']
    assert s['observed'].sum() == 4
    assert s['imputed'].sum() == 2
    assert np.isnan(s['values']).sum() == 5


def test_strict_window_needs_every_hour_observed():
    obs = np.ones(400, dtype=bool)
    assert window_is_strict(obs, 200)
    obs[199] = False
    assert not window_is_strict(obs, 200)
    obs[199] = True
    obs[223] = False
    assert not window_is_strict(obs, 200)
    obs[223] = True
    obs[224] = False
    assert window_is_strict(obs, 200)