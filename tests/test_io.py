import sys
import numpy as np
import pytest
import tifffile
import zarr

from evaluation import data, second
from sheetcut.__main__ import main
from sheetcut.extend import bounds, extend
from sheetcut.extract import select
from sheetcut.roi import level_zero


def test_mesh_cache_keys(monkeypatch, tmp_path):
    names, urls = [], []

    def fake(path, url):
        names.append(path.name)
        urls.append(url)
        return path

    for api in (data, second):
        monkeypatch.setattr(api, "fetch", fake)
    monkeypatch.setattr(tifffile, "imread", lambda *a, **k: np.ones((2, 3)))
    data.mesh(tmp_path, 58)
    second.vertices(tmp_path, 58)
    assert len(set(names)) == 6 and len(set(urls)) == 6
    assert all(n.startswith("PHerc0139_") for n in names[:3])
    assert all(n.startswith("PHerc1447_") for n in names[3:])


def test_guard_against_bypass():
    context = np.zeros((40, 42, 38), np.uint8)
    context[:, :, 10] = context[:, :, 18] = 1
    context[5, :, 10:19] = 1  # connection outside the small box
    context[38:, :, :] = 2
    p = (15, 17, 10)
    other = (15, 17, 18)
    assert select(context, p)[other]
    core = bounds(context.shape, (8, 8, 8), (24, 24, 22))
    ids, support = extend(context, core, np.zeros((24, 24, 22), bool))
    assert not select(ids, p, instances=True)[other]
    assert support[p] == 2 and support[5, 10, 10] == 1
    assert (ids[context == 2] == 0).all()
    with pytest.raises(ValueError):
        select(context, (38, 10, 10))


def test_ome_roi(tmp_path):
    for f in (2, 3):
        path = tmp_path / str(f)
        root = zarr.open_group(str(path), mode="w", zarr_format=f)
        root.create_array("0", data=np.ones((12, 13, 16), np.uint8), chunks=(8, 8, 8))
        attrs = [{"axes": [{"name": a} for a in "zyx"], "datasets": [{"path": "0"}]}]
        root.attrs["multiscales"] = attrs
        array = level_zero(path)
        assert array[bounds(array.shape, (0, 1, 2), (8, 9, 10))].sum() == 720
        attrs[0]["axes"] = list("xyz")
        root.attrs["multiscales"] = attrs
        with pytest.raises(ValueError, match="ZYX"):
            level_zero(path)


def test_255(monkeypatch, tmp_path):
    ct = np.zeros((16, 16, 16), np.uint8)
    ct[:, :, 5:8] = 255
    source = tmp_path / "pair.tif"
    out = tmp_path / "out"
    tifffile.imwrite(source, ct)
    monkeypatch.setattr(sys, "argv", ["sheetcut", "propose", str(source), str(source),
                                      str(out), "--foreground", "255"])
    main()
    norm = tifffile.imread(out/"normalized.tif")
    assert np.array_equal(norm.astype(np.uint8)*255, ct)

