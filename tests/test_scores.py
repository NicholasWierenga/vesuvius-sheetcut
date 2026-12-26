import numpy as np
from evaluation.score import retrieval, outcomes


def test_retrieval():
    a, b = np.ones(5, int), np.full(6, 2)
    good = {1: a, 2: b}
    assert retrieval(good) == dict(f1=1., recall=1., separation=1., retained=1.)
    assert outcomes(good)[1, 2] == "separate"
    merged = {1: a, 2: b-1}
    assert outcomes(merged)[1, 2] == "merged"
    assert retrieval(merged)["separation"] == 0
    lost = {1: a, 2: b*0}
    assert retrieval(lost)["separation"] == 0
    assert outcomes(lost)[1, 2] == "uncertain"
    assert retrieval(lost)["f1"] == .5


def test_self_does_not_score():
    labels = {1: np.arange(1, 7), 2: np.arange(7, 12)}
    assert retrieval(labels)["recall"] == 0
    assert retrieval(labels)["f1"] == 0

