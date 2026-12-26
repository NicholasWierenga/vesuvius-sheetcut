import itertools
import json
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi
import tifffile

from sheetcut.__main__ import main, patch
from sheetcut.cut import contacts, cover, propose
from sheetcut.forest import FULL


def fixture():
    lab = np.zeros((42, 38, 44), np.uint8)
    lab[:, :, 10:13] = lab[:, :, 20:23] = 1
    lab[:2, :, :] = 2
    ct = np.where(lab == 1, 160, 40).astype(np.uint8)
    noisy = lab.copy()
    noisy[16:23, 17:22, 13:20] = 1
    return ct, lab, noisy


@pytest.mark.parametrize("axis", range(3))
def test_bridge(axis):
    ct, clean, noisy = [x.swapaxes(2, axis) for x in fixture()]
    original = noisy.copy()
    ids, mask, info = propose(ct, noisy)
    assert np.array_equal(original, noisy)
    assert mask.any() and info["removed"] == mask.sum()
    assert np.all(clean[mask] == 0)
    assert np.array_equal(ids > 0, noisy == 1)
    assert len(np.unique(ids[noisy == 1])) == 2
    assert ndi.label(noisy == 1, FULL)[1] == 1
    assert ndi.label((noisy == 1) & ~mask, FULL)[1] == 2
    assert not propose(ct, clean)[1].any()
    assert not propose(np.full_like(ct, 100), noisy)[1].any()


def test_ignore_cannot_vote():
    ct, _, noisy = fixture()
    gap = noisy[:, :, 13:20]
    gap[gap == 0] = 2
    ids, mask, _ = propose(ct, noisy)
    assert not mask.any()
    assert (ids[noisy == 2] == 0).all()


def test_protect_nonforeground_and_invalid_input():
    ct, lab, _ = fixture()
    assert propose(ct, lab*0)[2]["removed"] == 0
    for bad in [lab.astype(float), lab+2, lab[:-1]]:
        with pytest.raises(ValueError):
            propose(ct, bad)


def test_edge_enumeration():
    b = np.zeros((3, 4, 3), int)
    b[0, 0, 0] = 1
    b[0, 0, 1] = 2
    b[1, 1, 1] = 3
    actual = [(a, c, len(i)) for a, c, i, j in contacts(b)]
    assert actual == [(1, 2, 1), (1, 3, 1), (2, 3, 1)]


def test_cover_bruteforce():
    rng = np.random.default_rng(74)
    subsets = np.array(list(itertools.product([False, True], repeat=8)))
    for _ in range(40):
        i, j = np.where(rng.random((4, 4)) > .5)
        j += 4
        prices = rng.integers(1, 15, 8)
        selected = cover(i, j, prices)
        valid = (subsets[:, i] | subsets[:, j]).all(1)
        assert prices[selected].sum() == (subsets[valid] @ prices).min()
        assert (np.isin(i, selected) | np.isin(j, selected)).all()


def test_reversible_cli(tmp_path, monkeypatch):
    ct, _, noisy = fixture()
    for name, data in (("ct", ct), ("labels", noisy)):
        tifffile.imwrite(tmp_path / (name+".tif"), data)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["sheetcut", args[0]] +
                            [str(tmp_path/a) for a in args[1:]])
        main()

    run("propose", "ct.tif", "labels.tif", "review")
    assert json.loads((tmp_path/"review/report.json").read_text())["removed"] > 0
    run("apply", "labels.tif", "review/changes.npz", "candidate.tif")
    run("undo", "candidate.tif", "review/changes.npz", "restored.tif")
    assert np.array_equal(noisy, tifffile.imread(tmp_path/"restored.tif"))
    with pytest.raises(ValueError):
        run("apply", "candidate.tif", "review/changes.npz", "duplicate.tif")
    with pytest.raises(FileExistsError):
        run("apply", "labels.tif", "review/changes.npz", "candidate.tif")

    with np.load(tmp_path/"review/changes.npz") as d:
        forged = dict(d)
    forged["indices"] = np.array([0], np.int64)
    with pytest.raises(ValueError, match="protected"):
        patch(noisy, forged)

