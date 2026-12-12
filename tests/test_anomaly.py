import numpy as np
import pytest
from gridwise.anomaly import tspulse_scores, WARMUP


def make(n):
    rng = np.random.default_rng(0)
    v = 10 + np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 0.1, n)
    return {'values': v, 'observed': np.ones(n, dtype=bool)}


def test_short_series_is_not_scored():
    assert tspulse_scores(make(100)) is None


def test_unobserved_hours_get_no_score():
    pytest.importorskip('tsfm_public')
    s = make(1200)
    s['observed'][700:710] = False
    score = tspulse_scores(s)
    assert len(score) == 1200
    assert np.isnan(score[:WARMUP]).all()
    assert np.isnan(score[700:710]).all()
    assert np.isfinite(score[WARMUP:700]).all()
def test_tspulse_scores_are_repeatable():
    pytest.importorskip('tsfm_public')
    s = make(1200)
    a = tspulse_scores(s)
    b = tspulse_scores(s)
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 0
    assert np.array_equal(a[both], b[both])