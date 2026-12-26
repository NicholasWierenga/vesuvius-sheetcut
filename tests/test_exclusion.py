"""Behavioral checks on synthetic data. No network, CT, or real annotations."""

import json
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi
import tifffile

from sheetcut.exclusion import preview, main, compete, marked_voxels
from evaluation.paired import leave_two_out, metrics, watershed_votes
from sheetcut.__main__ import digest
from sheetcut.forest import FULL


LEFT, RIGHT = (4, 4, 2), (4, 4, 8)


def sample(already=False):
    labels = np.zeros((9, 10, 11), np.uint8)
    labels[1:8, 1:9, 2] = 1
    labels[1:8, 1:9, 8] = 1
    if not already:
        labels[4, 4, 2:9] = 1
    labels[4, 4, 1] = 2
    return labels


def patch(labels, points):
    result = labels.copy()
    for zyx in points:
        result[zyx] = 0
    return dict(source=digest(labels), result=digest(result),
                indices=np.flatnonzero(labels != result).astype(np.int64))


@pytest.mark.parametrize("deleted", [[], [LEFT], [RIGHT], [LEFT, RIGHT]])
def test_unresolved_and_fallback(deleted):
    labels = sample()
    delta = patch(labels, deleted)
    assert preview(labels, delta, LEFT, RIGHT) == ("unresolved", None)
    status, selected = preview(labels, delta, LEFT, RIGHT, True)
    assert status == "provisional_watershed"
    assert selected[LEFT] and not selected[RIGHT] and not selected[4, 4, 1]
    assert ndi.label(selected, FULL)[1] == 1
    assert np.array_equal(labels, sample())


def test_cut_or_keep():
    labels = sample()
    status, selected = preview(labels, patch(labels, [(4, 4, 5)]), LEFT, RIGHT)
    assert status == "cut" and selected.sum() == 58
    assert selected[LEFT] and not selected[RIGHT] and not selected[4, 4, 1]
    labels = sample(already=True)
    status, selected = preview(labels, patch(labels, [LEFT]), LEFT, RIGHT)
    assert status == "already_separate" and selected.sum() == 56
    assert selected[LEFT] and not selected[RIGHT]


@pytest.mark.parametrize("reject", [LEFT, (0, 0, 0), (4, 4, 1), (-1, 4, 2),
                                    (9, 4, 2), (4.0, 4, 2), (True, 4, 2), (1, 2)])
def test_invalid(reject):
    labels = sample()
    with pytest.raises(ValueError):
        preview(labels, patch(labels, []), LEFT, reject)


def test_bad_digest():
    labels = sample()
    delta = patch(labels, [(4, 4, 5)])
    labels[0, 0, 0] = 2
    with pytest.raises(ValueError):
        preview(labels, delta, LEFT, RIGHT)


def test_equivalence_of_cropped_and_cached_markers():
    labels = sample()
    raw = ndi.label(labels == 1, FULL)[0]
    coords = np.argwhere(np.ones(raw.shape, bool))
    a, b = (int(np.ravel_multi_index(p, labels.shape)) for p in (LEFT, RIGHT))
    elev = -ndi.distance_transform_edt(raw > 0)
    box = ndi.find_objects(raw)[0]
    votes = watershed_votes(raw, coords, a, b, box, elev)
    for signal, hits in zip((None, elev), votes):
        marked = compete(raw > 0, LEFT, RIGHT, signal).ravel()
        inverse = compete(raw > 0, RIGHT, LEFT, signal).ravel()
        assert np.array_equal(hits, marked)
        assert np.array_equal((raw.ravel() > 0) & ~hits, inverse)


def test_eval_tie_break_exclusion_and_severe_threshold():
    points = np.array([0, 2, 4])
    _, choices = leave_two_out(points, np.array([2, 1, 2]), (1, 1, 5))
    assert choices.tolist() == [1, 0, 1]
    tp = np.array([False, False, True, True, True, True, True, False])
    fp = np.array([False, False, False, False, False, False, False, True])
    f1, recall, wrong, severe = metrics(np.array([1, 1, 1, 1, 1, 1, 0, 0], bool),
                                       np.array([tp, fp]), 5)
    assert (f1, recall, wrong, severe) == (8/9, 4/5, 0., 1)


def test_cli_refusal(tmp_path, monkeypatch):
    labels = sample()
    tifffile.imwrite(tmp_path/"src.tif", labels, photometric="minisblack")
    np.savez(tmp_path/"delta.npz", **patch(labels, []))
    argv = ["exclusion", str(tmp_path/"src.tif"), str(tmp_path/"delta.npz"),
            str(tmp_path/"result"), "--keep", *map(str, LEFT), "--exclude", *map(str, RIGHT)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads((tmp_path/"result"/"decision.json").read_text())
    assert report["status"] == "unresolved" and report["selection"] is None
    assert not (tmp_path/"result"/"selection.tif").exists()
    with pytest.raises(FileExistsError):
        main()


def annotation():
    roi = dict(origin_zyx=[300, 100, 40], size=[9, 10, 11], original_shape=[375, 150, 60])
    points = {"30": {"p": [42.5, 104.1, 304], "wind_a": -1.},
              "31": {"p": [47.9, 103.9, 304], "wind_a": 0.}}
    doc = dict(vc_pointcollections_json_version="1", collections={"8": dict(points=points)})
    return roi, doc


@pytest.mark.parametrize("bad", [None, False, "-1", -1, 0.5, np.inf, np.nan])
def test_ambiguous_annotations(bad):
    roi, doc = annotation()
    doc["collections"]["8"]["points"]["31"]["wind_a"] = bad
    with pytest.raises(ValueError):
        marked_voxels(doc, "8", "30", "31", roi, sample().shape)


def test_bad_origin_or_position():
    roi, doc = annotation()
    for bad in ({"origin_zyx": [0, 0, 0]}, {"size": [9, 9, 8]},
                {"original_shape": [300, 90, 90]}):
        with pytest.raises(ValueError):
            marked_voxels(doc, "8", "30", "31", {**roi, **bad}, sample().shape)
    for bad in ([47.9, 1., np.nan], [47.9, True, 1.], [47., 1.], [42., 104., 304.]):
        doc["collections"]["8"]["points"]["31"]["p"] = bad
        with pytest.raises(ValueError):
            marked_voxels(doc, "8", "30", "31", roi, sample().shape)


def test_vc_input_matches_local(tmp_path, monkeypatch):
    labels = sample()
    delta = patch(labels, [(4, 4, 5)])
    roi, doc = annotation()
    tifffile.imwrite(tmp_path/"src.tif", labels, photometric="minisblack")
    np.savez(tmp_path/"delta.npz", **delta)
    (tmp_path/"points.json").write_text(json.dumps(doc))
    (tmp_path/"origin.json").write_text(json.dumps(roi))
    argv = ["exclusion", str(tmp_path/"src.tif"), str(tmp_path/"delta.npz"),
            str(tmp_path/"result"), "--from-vc", str(tmp_path/"points.json"), "8", "30", "31",
            "--origin-json", str(tmp_path/"origin.json")]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads((tmp_path/"result"/"decision.json").read_text())
    selected = tifffile.imread(tmp_path/"result"/"selection.tif")
    status, reference = preview(labels, delta, LEFT, RIGHT)
    assert status == report["status"] == "cut" and np.array_equal(reference, selected)
    assert report["keep"] == list(LEFT) and report["exclude"] == list(RIGHT)
    assert report["selection"] == digest(selected)
