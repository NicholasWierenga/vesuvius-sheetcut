"""Synthetic regression cases for the matched three-mark benchmark."""
from hashlib import sha256

import numpy as np
import pytest

from benchmark.controls import WatershedBox
from benchmark.prompts import rows
from benchmark.score import act, metrics


CASE = {"scroll": "mock", "index": [1, 2, 3]}


def test_prompts_use_nearest_foreign_before_connectivity():
    # The nearest negative to K=195 is on the isolated row. A farther one
    # on K's own row must not substitute, even though a valid P exists.
    raw = np.zeros((1, 3, 96), np.int32)
    raw[0, 0, 3] = 1
    raw[0, 2, :] = 2
    probes = {1: np.array([195, 205, 215, 225, 259]),
              2: np.array([3, 200, 210, 220, 230])}
    qs, stats = rows(CASE, probes, raw)
    assert not any(q["keep"] == 195 for q in qs)
    assert stats["probes"] == 10 and stats["joined"] < 10
    for q in qs:
        assert raw.flat[q["keep"]] == raw.flat[q["protect"]] == raw.flat[q["exclude"]] > 0


def test_continuation_distance_floor_ties_and_hash():
    raw = np.ones((1, 1, 128), np.int32)
    near = {1: np.array([5, 6, 7, 8, 36]), 2: np.arange(12, 17)}
    qs, stats = rows(CASE, near, raw)
    assert not qs and stats["joined"] == 10 and stats["eligible"] == 0
    near[1][-1] = 37
    qs, _ = rows(CASE, near, raw)
    assert [(q["keep"], q["protect"]) for q in qs] == [(5, 37), (37, 5)]

    probes = {1: np.array([55, 58, 72, 117, 121]), 2: np.array([11, 33, 53, 57, 89])}
    qs, stats = rows(CASE, probes, raw)
    q = next(q for q in qs if q["keep"] == 55)
    assert q["exclude"] == 53 and q["protect"] == 117  # ties at 2 and 64 +/- 2
    assert stats["sampled"] == 2
    for winding in probes:
        group = [r for r in qs if r["winding"] == winding]
        expected = min(group, key=lambda r: sha256(
            f"mock-1-2-3,{r['keep']}".encode("ascii")).digest())
        assert [r for r in group if r["sampled"]] == [expected]


def test_withheld_clicks_and_exact_thresholds():
    # K=0, P=1 and X=7 leave five same-winding and fifteen foreign targets.
    raw = np.ones(23, np.int32)
    probes = {1: np.arange(7), 2: np.arange(7, 23)}
    cut = raw.copy()
    cut[6:8] = 2
    cut[15:] = 2
    below = cut.copy()
    below[15] = 1
    methods = {"raw": (False, raw), "three": (True, cut), "flat": (True, below)}
    original, edited, weaker = metrics(0, 1, 7, probes, 1, raw, methods)
    assert (original["tp"], original["fp"], original["f1"]) == (5, 15, .4)
    assert (edited["tp"], edited["fp"], edited["f1"]) == (4, 7, .5)
    assert edited["recall"] == .8 and edited["wrong"] == 7/15
    assert edited["gain"] == edited["severe"] == edited["leak"] == 1
    assert weaker["gain"] == 0 and weaker["severe"] == 1
    # One missed target out of six is below the severe-loss boundary.
    six = {1: np.arange(8), 2: np.arange(8, 23)}
    one_loss = cut.copy()
    one_loss[7], one_loss[8] = 1, 2
    result, = metrics(0, 1, 8, six, 1, raw, {"three": (True, one_loss)})
    assert result["recall"] == 5/6 and not result["severe"]


def test_severed_positive_and_abstention_restore_original_leaks():
    raw = np.ones(10, np.int32)
    probes = {1: np.arange(5), 2: np.arange(5, 10)}
    cut = np.array([1, 2, 1, 1, 1, 2, 2, 2, 2, 2])
    k, p, x = 0, 1, 5
    assert act(cut, k, p, x, False) and not act(cut, k, p, x)
    assert not act(raw, k, p, x, False)  # an exterior bypass rejoins K and X
    methods = {"two": (True, cut), "three": (False, cut)}
    two, three = metrics(k, p, x, probes, 1, raw, methods)
    assert two["f1"] == 1 and not two["leak"]
    assert not three["accepted"] and three["leak"] and three["fp"] == 4
    assert three["recall"] == 1 and not three["severe"] and not three["gain"]
    for i in (k, p, x):
        missing = cut.copy()
        missing[p] = 1
        missing[i] = 0
        assert not act(missing, k, p, x)


@pytest.mark.parametrize("mode", ["flat", "edt"])
def test_watershed_distinguishes_thin_neck_and_disconnected_positives(mode):
    lab = np.zeros((17, 13, 29), np.uint8)
    lab[4:7, 1:12, 1:28] = lab[10:13, 1:12, 1:28] = 1
    lab[7:10, 6, 19] = 1
    lab[8, 3, 3] = 2
    k, p, x = (5, 6, 4), (5, 6, 7), (11, 6, 19)
    pick, acted = WatershedBox(lab).select(k, p, x, mode)
    assert acted and pick[k] and pick[p] and not pick[x]
    assert not pick[8, 3, 3] and pick[5, 6, 26] == (mode == "edt")

    # Equal marker IDs on opposite sides of a bottleneck are disconnected.
    line = np.zeros((3, 3, 17), np.uint8)
    line[1, 1, 1:16] = 1
    pick, acted = WatershedBox(line).select((1, 1, 2), (1, 1, 13), (1, 1, 8), mode)
    assert not acted and np.array_equal(pick, line == 1)
