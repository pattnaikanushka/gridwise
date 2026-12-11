
import numpy as np
from gridwise.anomaly import tspulse_scores


def test_tspulse_scores_output_length():
    series = {
        "values": np.ones(100, dtype=np.float32)
    }

    scores = tspulse_scores(series)

    assert len(scores) == len(series["values"])
