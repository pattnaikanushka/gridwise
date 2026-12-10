import numpy as np
from sklearn.metrics import f1_score


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def nrmse(y, p):
    """RMSE divided by the mean of the real values (our own definition)."""
    m = float(np.mean(y))
    return rmse(y, p) / m if m > 0 else float('nan')


def best_threshold(scores, labels):
    """Pick the score cut-off with the best F1. Use on TRAIN buildings only."""
    qs = list(np.arange(0.80, 0.99, 0.01)) + list(np.arange(0.99, 0.9996, 0.0005))
    best_f1, best_th = -1.0, None
    for q in qs:
        th = float(np.quantile(scores, q))
        f1 = f1_score(labels, scores > th, zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return best_th


def event_recall(labels, flags):
    """Of the labelled anomaly stretches, how many had at least one flagged hour inside?"""
    labels = np.asarray(labels)
    flags = np.asarray(flags)
    hits, events, i = 0, 0, 0
    n = len(labels)
    while i < n:
        if labels[i] == 1:
            j = i
            while j < n and labels[j] == 1:
                j += 1
            events += 1
            hits += int(flags[i:j].any())
            i = j
        else:
            i += 1
    return hits, events