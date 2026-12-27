"""Paired comparison of two methods on the same starts."""
import numpy as np
from scipy.stats import binomtest


def compare(a, b, draws=10000):
    """a, b: dicts (mass, mu, seed) -> success. Returns wins and losses of a, the exact McNemar p-value and a 95%
    interval of the difference in success, bootstrapped over seeds because a seed's start is shared by all cells."""
    assert a.keys() == b.keys()
    diff = {}
    for key in a:
        diff.setdefault(key[2], []).append(int(a[key]) - int(b[key]))
    diff = np.array(list(diff.values()))  # (seeds, cells)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    pick = np.random.default_rng(0).integers(len(diff), size=(draws, len(diff)))
    low, high = np.percentile(diff.mean(1)[pick].mean(1), [2.5, 97.5])
    return dict(wins=wins, losses=losses, p=float(p), difference=float(diff.mean()), low=float(low), high=float(high))
