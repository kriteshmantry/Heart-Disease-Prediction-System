import numpy as np
from sklearn.metrics import recall_score

from src.evaluate import scores, tune_threshold


def test_threshold_is_highest_that_meets_recall():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1])
    p = np.array([.9, .8, .7, .3, .6, .2, .1, .4, .55, .35])
    t = tune_threshold(y, p, target_recall=0.8)
    assert recall_score(y, p >= t) >= 0.8
    higher = p[p > t].min()   # the next threshold up must miss the target
    assert recall_score(y, p >= higher) < 0.8


def test_scores_confusion_adds_up():
    y = np.array([1, 0, 1, 0, 1])
    p = np.array([.9, .6, .4, .1, .7])
    s = scores(y, p, 0.5)
    assert sum(s["confusion"].values()) == len(y)
    assert s["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
