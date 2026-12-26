"""Offline checks for honest frame provenance in the standalone viewer."""
from hashlib import sha256
import json
import sys

import numpy as np
import pytest

from sheetcut.__main__ import digest, save
from viewer.polish import review


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path


def read_json(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def bound(tmp_path):
    labels = np.zeros((9, 10, 11), np.uint8)
    labels[4, 4, 1:10] = 1
    labels[2, 3, 4] = 2
    ct = np.full_like(labels, 80)
    removed = labels.copy()
    removed[4, 4, 5] = 0
    proposal = tmp_path/"proposal"
    proposal.mkdir()
    report = dict(schema=1, shape=list(labels.shape), order="ZYX", removed=1,
                  ct=digest(ct), normalized=digest(labels), result=digest(removed))
    write_json(proposal/"report.json", report)
    np.savez(proposal/"changes.npz", source=digest(labels), result=digest(removed),
             indices=np.flatnonzero(labels != removed).astype(np.int64))
    save(tmp_path/"ct.tif", ct)
    save(tmp_path/"labels.tif", labels)
    seed, origin, pitch, offset = [4, 4, 2], [0, 20, 30], [9.1, 5., 2.], [-8., 0., 2.5]
    frame = write_json(tmp_path/"frame.json", dict(
        schema=1, shape=list(labels.shape), volume="test-grid", ct=digest(ct),
        normalized=digest(labels), origin_zyx=origin, voxel_um_zyx=pitch, offset_um_zyx=offset))
    gate = write_json(tmp_path/"gate.json", dict(
        seed_zyx=seed, decision="offer", reason="Synthetic bridge", placement="bound locally",
        ct=digest(ct), source=digest(labels), proposed_result=digest(removed), volume="test-grid",
        origin_zyx=origin, pitch_um_zyx=pitch, offset_um_zyx=offset,
        frame_sha256=sha256(frame.read_bytes()).hexdigest()))
    inputs = (tmp_path/"ct.tif", tmp_path/"labels.tif", proposal, tmp_path/"view")
    opts = dict(seed=seed, origin=origin, voxel_um=pitch, offset_um=offset, gate=gate, frame=frame)
    return inputs, opts


@pytest.mark.parametrize("key,value", [
    ("origin", [999, 20, 30]), ("voxel_um", [9.1, 5., 4.]), ("offset_um", [0., 0., 0.]),
    ("frame", None), ("gate", None),
])
def test_standalone_rejects_unverified_binding(bound, key, value):
    args, opts = bound
    opts[key] = value
    with pytest.raises(ValueError, match="(?i)frame"):
        review.build(*args, **opts)
    assert not args[-1].exists()


@pytest.mark.parametrize("bad", [None, "", "a"*64])
def test_missing_or_fabricated_gate_digest(bound, bad):
    args, opts = bound
    d = read_json(opts["gate"])
    if bad is None:
        d.pop("frame_sha256")
    else:
        d["frame_sha256"] = bad
    write_json(opts["gate"], d)
    with pytest.raises(ValueError, match="frame|Frame"):
        review.build(*args, **opts)
    assert not args[-1].exists()


@pytest.mark.parametrize("field,value", [
    ("schema", True), ("origin_zyx", [False, 20, 30]), ("origin_zyx", [0, 20, 31]),
    ("voxel_um_zyx", [5., 9.1, 2.]), ("offset_um_zyx", [-8., 0., 3.5]),
    ("volume", "another-grid"), ("ct", "0"*64), ("normalized", "1"*64),
    ("shape", [9, 11, 10]),
])
def test_even_an_exact_digest_does_not_bind_wrong_metadata(bound, field, value):
    args, opts = bound
    meta = read_json(opts["frame"])
    meta[field] = value
    write_json(opts["frame"], meta)
    gate = read_json(opts["gate"])
    gate["frame_sha256"] = sha256(opts["frame"].read_bytes()).hexdigest()
    write_json(opts["gate"], gate)
    with pytest.raises(ValueError, match="Frame does not match"):
        review.build(*args, **opts)
    assert not args[-1].exists()


def test_standalone_cli_and_schema_two_receipt(bound, tmp_path, monkeypatch):
    args, opts = bound
    argv = ["review.py", "build", *args, "--seed", *opts["seed"], "--origin", *opts["origin"],
            "--voxel-um", *opts["voxel_um"], "--offset-um", *opts["offset_um"],
            "--gate", opts["gate"], "--frame", opts["frame"]]
    monkeypatch.setattr(sys, "argv", list(map(str, argv)))
    review.main()
    manifest = args[-1]/"review.json"
    info = read_json(manifest)
    assert info["gate"]["frame_checked_at_build"] is True
    assert set(p.name for p in args[-1].iterdir()) == {"index.html", "review.json"}
    choice = dict(schema=2, action="accept", review_id=info["review_id"],
                  cursor_zyx=info["seed"], selection_digest=info["after_digest"],
                  **review.choice_frame(info, info["seed"]))
    path = write_json(tmp_path/"choice.json", choice)
    result = tmp_path/"result"
    review.consume(*args, path, result, gate=opts["gate"])
    receipt = read_json(result/"receipt.json")
    assert receipt["placement"] == "bound locally"
    assert receipt["frame_sha256"] == sha256(opts["frame"].read_bytes()).hexdigest()
    assert receipt["volume"] == "test-grid"
    assert receipt["seed_source_zyx"] == [4, 24, 32]
    # A review predating the original-frame check must be rebuilt.
    info["gate"].pop("frame_checked_at_build")
    write_json(manifest, info)
    with pytest.raises(ValueError, match="frame"):
        review.consume(*args, path, tmp_path/"stale", gate=opts["gate"])
    assert not (tmp_path/"stale").exists()
