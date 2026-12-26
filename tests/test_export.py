import json
import sys

import numpy as np
import pytest
import zarr

from sheetcut.__main__ import digest, save
from sheetcut.export import main, pick
from sheetcut.extract import select
from sheetcut.roi import level_zero


def test_export_placement_and_preservation(tmp_path, monkeypatch):
    labels = np.zeros((9, 11, 66), np.uint8)
    labels[1, 2, 1] = 1
    labels[2, 3, 2:] = 1  # touches seed diagonally, crosses a chunk
    labels[-1] = 2
    labels[4, 5, 6] = 1  # separate component
    source, info, out = tmp_path/"input.tif", tmp_path/"origin.json", tmp_path/"pick.ome.zarr"
    save(source, labels)
    original = source.read_bytes()
    info.write_text(json.dumps(dict(origin_zyx=[10, 20, 30], size=list(labels.shape),
                                   original_shape=[50, 60, 123])))
    monkeypatch.setattr(sys, "argv", ["export", str(source), str(out), "1", "2", "1",
                                      "--origin-json", str(info), "--voxel-um", "4", "2", "1",
                                      "--offset-um", "-1", "3", "7"])
    main()
    assert source.read_bytes() == original
    assert json.loads((out/".zgroup").read_text())["zarr_format"] == 2
    root = zarr.open_group(str(out), mode="r")
    meta = root.attrs["sheetcut"]
    assert (meta["origin_zyx"], meta["seed_global_zyx"]) == ([10, 20, 30], [11, 22, 31])
    assert meta["input_digests"]["labels"] == digest(labels)
    assert root["labels"].attrs["labels"] == ["status"]
    assert root["labels/status"].attrs["image-label"]["version"] == "0.4"
    for group in (root, root["labels/status"]):
        image = group.attrs["multiscales"][0]
        assert image["version"] == "0.4"
        assert [a["name"] for a in image["axes"]] == list("zyx")
        assert all(a["unit"] == "micrometer" for a in image["axes"])
        assert image["datasets"][0]["coordinateTransformations"] == [
            {"type": "scale", "scale": [4., 2., 1.]},
            {"type": "translation", "translation": [39., 43., 37.]}]
    expected = select(labels, [1, 2, 1]).astype(np.uint8)
    assert level_zero(out)[:].tobytes() == expected.tobytes()
    status = level_zero(out/"labels/status")[:]
    assert np.array_equal(status, np.where(labels == 2, 3, expected*2))
    assert (digest(status), digest(expected)) == (meta["status_digest"], meta["selection_digest"])
    with pytest.raises(FileExistsError):
        main()
    assert np.array_equal(level_zero(out)[:], expected)


def test_grown_clipping(tmp_path, monkeypatch):
    context = np.zeros((8, 9, 10), np.uint8)
    context[3, 4, :] = 1
    context[-1] = 2
    ids = np.zeros_like(context, dtype=np.int32)
    ids[3, 4, :8] = 901
    ids[3, 4, 8] = 42
    support = (ids > 0).astype(np.uint8)
    support[3, 4, 3:6] = 2
    valid = np.ones_like(context)
    valid[:, :, 1] = 0
    grown, out = tmp_path/"grown", tmp_path/"pick.zarr"
    grown.mkdir()
    save(grown/"instances.tif", ids)
    save(grown/"support.tif", support)
    save(tmp_path/"valid.tif", valid)
    save(tmp_path/"context.tif", context)
    monkeypatch.setattr(sys, "argv", [
        "export", str(tmp_path/"context.tif"), str(out), "3", "4", "4", "--grown", str(grown),
        "--origin", "4", "5", "6", "--voxel-um", "1", "2", "3",
        "--validity", str(tmp_path/"valid.tif")])
    main()
    assert level_zero(out)[:].sum() == 6
    status = level_zero(out/"labels/status")[:]
    assert status[3, 4].tolist() == [0, 3, 1, 2, 2, 2, 1, 1, 0, 3]
    assert (status[valid == 0] == 3).all() and (status[-1] == 3).all()
    with pytest.raises(ValueError, match="Seed"):
        pick(context, [3, 4, 1], (ids, support), valid)
    support[3, 4, 0] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        pick(context, [3, 4, 4], (ids, support))


def test_refuse_bad_export(tmp_path, monkeypatch):
    source = tmp_path/"input.tif"
    save(source, np.ones((8, 9, 10), np.uint8))
    store = tmp_path/"reference.zarr"
    zarr.open_group(str(store), mode="w-", zarr_format=3)
    for out, scale in [(tmp_path/"bad.zarr", "nan"), (tmp_path/"bad.zarr", "0"),
                       (store/"nested.zarr", "1")]:
        monkeypatch.setattr(sys, "argv", [
            "export", str(source), str(out), "1", "2", "3",
            "--origin", "0", "0", "0", "--voxel-um", "1", "1", scale])
        with pytest.raises(ValueError):
            main()
        assert not out.exists()
