"""Offline synthetic contract checks for the local CT and label crop command."""
from hashlib import sha256
import json
import sys

import numpy as np
import pytest
import tifffile
import zarr

from sheetcut.__main__ import digest

SHAPE = (20, 22, 25)
ORIGIN = (3, 4, 5)
SIZE = (14, 14, 15)
MARGIN = 3
PITCH = (8.5, 6.25, 3.0)
OFFSET = (-17., 12.5, 0.)
VOLUME = "synthetic/scan-1"
FILES = {"ct.tif", "labels.tif", "context.tif", "origin.json", "frame.json"}


@pytest.fixture(autouse=True)
def serial_zarr():
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        yield


def arrays():
    z, y, x = np.indices(SHAPE, dtype=np.uint16)
    ct = ((41*z + 7*y + 3*x) % 256).astype(np.uint8)
    labels = ((z + y + x) % 7 == 1).astype(np.uint8)
    labels[3, 4, 5] = 2      # first core voxel
    labels[16, 17, 19] = 2   # last core voxel
    labels[0, 1, 2] = 2      # margin only
    return ct, labels


def bare(path, data, version=3, axes="zyx"):
    attrs = {}
    if axes is not None:
        if version == 2:
            attrs["attributes"] = {"_ARRAY_DIMENSIONS": list(axes)}
        else:
            attrs["dimension_names"] = tuple(axes)
    zarr.create_array(path, data=data, zarr_format=version, chunks=data.shape,
                      compressors=None, **attrs)
    return path


def ome(path, data, *, axes="zyx", scale=PITCH, offset=OFFSET,
        version=2, multiple=False):
    axis = [dict(name=k, type="space", unit="micrometer") for k in axes]
    transforms = [dict(type="scale", scale=list(scale)),
                  dict(type="translation", translation=list(offset))]
    levels = [dict(path="native", coordinateTransformations=transforms)]
    image = dict(axes=axis, datasets=levels)
    images = [image, image] if multiple else [image]
    root = zarr.open_group(path, mode="w", zarr_format=version)
    if version == 2:
        root.attrs["multiscales"] = [dict(item, version="0.4") for item in images]
    else:
        root.attrs["ome"] = dict(version="0.5", multiscales=images)
    # These cross chunk boundaries and differ from the unrelated array '0'.
    root.create_array("native", data=data, chunks=(11, 12, 13), compressors=None)
    root.create_array("0", data=np.zeros_like(data), chunks=data.shape, compressors=None)
    return path


def snapshot(root):
    """Include empty directories as well as every original file."""
    return {p.relative_to(root): sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            for p in root.rglob("*")}


def call(monkeypatch, inputs, out, *, origin=ORIGIN, size=SIZE, pitch=PITCH,
         offset=OFFSET, volume=VOLUME, margin=MARGIN, foreground=None):
    import prepare
    args = ["prepare", *inputs, out, "--origin", *origin, "--voxel-um", *pitch, "--volume", volume]
    for name, values in (("--size", size), ("--offset-um", offset),
                         ("--margin", None if margin is None else [margin]),
                         ("--foreground", None if foreground is None else [foreground])):
        if values is not None:
            args.extend([name, *values])
    monkeypatch.setattr(sys, "argv", list(map(str, args)))
    prepare.main()


def rejected(monkeypatch, tmp_path, inputs, out=None, **kw):
    original = snapshot(tmp_path)
    with pytest.raises((ValueError, FileExistsError, SystemExit)) as exc:
        call(monkeypatch, inputs, out if out is not None else tmp_path/"result", **kw)
    if isinstance(exc.value, SystemExit):
        assert exc.value.code != 0
    assert snapshot(tmp_path) == original


def read(path):
    return tifffile.imread(path, maxworkers=1)


def verify(out, ct, labels):
    core = tuple(slice(o, o+n) for o, n in zip(ORIGIN, SIZE))
    outer = tuple(slice(o-MARGIN, o+n+MARGIN) for o, n in zip(ORIGIN, SIZE))
    assert FILES <= {p.name for p in out.iterdir()}
    for name, expected in (("ct", ct[core]), ("labels", labels[core]), ("context", labels[outer])):
        observed = read(out/(name+".tif"))
        assert observed.dtype == np.uint8
        np.testing.assert_array_equal(observed, expected)
    roi = json.loads((out/"origin.json").read_bytes())
    frame = json.loads((out/"frame.json").read_bytes())
    assert roi["size"] == list(SIZE) and roi["original_shape"] == list(SHAPE)
    assert frame["origin_zyx"] == roi["origin_zyx"] == list(ORIGIN)
    assert frame["schema"] == 1 and frame["volume"] == VOLUME
    assert frame["shape"] == list(SIZE)
    assert frame["voxel_um_zyx"] == list(PITCH) and frame["offset_um_zyx"] == list(OFFSET)
    assert frame["ct"] == digest(ct[core]) and frame["normalized"] == digest(labels[core])


@pytest.mark.parametrize("version", [2, 3])
def test_bare_array_roundtrip(monkeypatch, tmp_path, version):
    ct, labels = arrays()
    inputs = [bare(tmp_path/"ct.zarr", ct, version), bare(tmp_path/"labels.zarr", labels, version)]
    original = snapshot(tmp_path)
    out = tmp_path/"result"
    call(monkeypatch, inputs, out)
    verify(out, ct, labels)
    assert (read(out/"context.tif")==2).sum() == 3
    assert (read(out/"labels.tif")==2).sum() == 2
    assert {p:v for p,v in snapshot(tmp_path).items() if p.parts[0]!=out.name} == original
    rejected(monkeypatch, tmp_path, inputs, out=out)


@pytest.mark.parametrize("version", [2, 3])
def test_ome_first_named_level_and_source_registration(monkeypatch, tmp_path, version):
    ct, labels = arrays()
    inputs = [ome(tmp_path/"ct.zarr", ct, version=version),
              ome(tmp_path/"labels.zarr", labels, version=version)]
    out = tmp_path/"result"
    call(monkeypatch, inputs, out)
    verify(out, ct, labels)
    rejected(monkeypatch, tmp_path, inputs, out=tmp_path/"bad_scale", pitch=PITCH[::-1])
    rejected(monkeypatch, tmp_path, inputs, out=tmp_path/"bad_offset", offset=(0.,0.,0.))


def test_binary_encoding_is_explicit_in_core_and_margin(monkeypatch, tmp_path):
    ct, labels = arrays()
    binary = (labels==1).astype(np.uint8)
    binary[0,1,2] = 1
    inputs = [bare(tmp_path/"ct.zarr", ct, axes=None),
              bare(tmp_path/"labels.zarr", binary*255, axes=None)]
    rejected(monkeypatch, tmp_path, inputs)
    out = tmp_path/"result"
    call(monkeypatch, inputs, out, foreground=255)
    verify(out, ct, binary)


def test_default_cube_and_margin_at_exact_boundary(monkeypatch, tmp_path):
    # Sparse Zarr stores exercise both default values without a large generated array.
    paths = [tmp_path/"scan", tmp_path/"labels"]
    for path, fill in zip(paths, (13, 0)):
        zarr.create_array(path, shape=(192,)*3, chunks=(64,)*3, dtype="u1", fill_value=fill,
                          compressors=None, zarr_format=3)
    src = zarr.open_array(paths[1], mode="r+")
    src[0,0,0], src[32,32,32], src[159,159,159], src[191,191,191] = 2, 1, 2, 1
    out = tmp_path/"result"
    call(monkeypatch, paths, out, origin=(32,)*3, size=None, margin=None, offset=None)
    context, lab = read(out/"context.tif"), read(out/"labels.tif")
    assert context.shape == (192,)*3 and lab.shape == (128,)*3
    assert context[0,0,0] == 2 and context[-1,-1,-1] == 1
    assert lab[0,0,0] == 1 and lab[-1,-1,-1] == 2
    assert np.array_equal(context[32:160,32:160,32:160], lab)
    assert json.loads((out/"frame.json").read_bytes())["offset_um_zyx"] == [0.,0.,0.]


@pytest.fixture
def pair(tmp_path):
    ct, lab = arrays()
    return bare(tmp_path/"scan", ct), bare(tmp_path/"labels", lab)


@pytest.mark.parametrize("axis,side", [(a,s) for a in range(3) for s in ("low","high")])
def test_no_partial_margins(pair, monkeypatch, tmp_path, axis, side):
    origin = list(ORIGIN)
    origin[axis] = MARGIN-1 if side=="low" else SHAPE[axis]-SIZE[axis]-MARGIN+1
    rejected(monkeypatch, tmp_path, pair, origin=origin)


@pytest.mark.parametrize("bad", [
    dict(margin=0), dict(margin=65), dict(size=(7,14,15)), dict(volume=" "),
    dict(pitch=(0.,2.,3.)), dict(pitch=("nan",2.,3.)), dict(offset=(0.,"inf",0.)),
    dict(foreground=2), dict(foreground=255),
])
def test_reject_bad_option_without_writing(pair, monkeypatch, tmp_path, bad):
    rejected(monkeypatch, tmp_path, pair, **bad)


@pytest.mark.parametrize("index", [0,1])
def test_no_output_inside_source(pair, monkeypatch, tmp_path, index):
    rejected(monkeypatch, tmp_path, pair, out=pair[index])
    rejected(monkeypatch, tmp_path, pair, out=pair[index]/"nested"/"new")


@pytest.mark.parametrize("fault", ["wrong_axes", "mismatched_shape", "ct_u16", "labels_u16",
                                   "two_dimensions", "invalid_halo", "mixed_binary_halo"])
def test_reject_invalid_array(pair, monkeypatch, tmp_path, fault):
    ct, lab = arrays()
    inputs = list(pair)
    options = {}
    invalid = tmp_path/"invalid"
    if fault == "wrong_axes":
        inputs[0] = bare(invalid, ct, axes="xyz")
    elif fault == "mismatched_shape":
        inputs[1] = bare(invalid, lab[:,:,:-1])
    elif fault == "ct_u16":
        inputs[0] = bare(invalid, ct.astype(np.uint16))
    elif fault == "labels_u16":
        inputs[1] = bare(invalid, lab.astype(np.uint16))
    elif fault == "two_dimensions":
        inputs[1] = bare(invalid, lab[0], axes="yx")
    else:
        if fault == "mixed_binary_halo":
            lab = (lab==1).astype(np.uint8)*255
            options["foreground"] = 255
        lab[0,1,2] = 2 if options else 3
        inputs[1] = bare(invalid, lab)
    rejected(monkeypatch, tmp_path, inputs, **options)


@pytest.mark.parametrize("change", [dict(scale=PITCH[::-1]), dict(offset=(0.,0.,0.)),
                                    dict(axes="xyz"), dict(multiple=True)])
def test_ome_incompatible_inputs(pair, monkeypatch, tmp_path, change):
    inputs = [pair[0], ome(tmp_path/"metadata", arrays()[1], **change)]
    rejected(monkeypatch, tmp_path, inputs)


def test_ome_unit_conversion_and_composed_translation(pair, monkeypatch, tmp_path):
    ct, lab = arrays()
    # Dataset first, then the image-wide scale. Both transforms are in nm.
    path = ome(tmp_path/"nanometers", ct, scale=[n*500 for n in PITCH],
               offset=[n*500 for n in OFFSET])
    root = zarr.open_group(path, mode="r+")
    image = root.attrs["multiscales"][0]
    for axis in image["axes"]:
        axis["unit"] = "nanometer"
    image["coordinateTransformations"] = [dict(type="scale", scale=[2,2,2])]
    root.attrs["multiscales"] = [image]
    out = tmp_path/"converted"
    call(monkeypatch, [path, pair[1]], out)
    verify(out, ct, lab)
    image["coordinateTransformations"] = [dict(type="affine")]
    root.attrs["multiscales"] = [image]
    rejected(monkeypatch, tmp_path, [path, pair[1]])


def test_prepared_frame_and_context_reach_guided_review(monkeypatch, tmp_path):
    import guided

    # A prescribed one-voxel seam on a line isolates the file handoff from the solver.
    ct, _ = arrays()
    lab = np.zeros(SHAPE, np.uint8)
    z, y, x = ORIGIN
    lab[z+7, y+7, x+2:x+13] = 1
    lab[z+1, y+1, x+1] = 2
    inputs = [bare(tmp_path/"ct", ct), bare(tmp_path/"lab", lab)]
    out = tmp_path/"prepared"
    call(monkeypatch, inputs, out)
    core = read(out/"labels.tif")
    changed = core.copy()
    changed[7, 7, 7] = 0
    proposal = tmp_path/"proposal"
    proposal.mkdir()
    report = dict(schema=1, order="ZYX", shape=list(SIZE), removed=1,
                  ct=digest(read(out/"ct.tif")), normalized=digest(core), result=digest(changed))
    (proposal/"report.json").write_text(json.dumps(report), encoding="utf-8")
    np.savez(proposal/"changes.npz", source=digest(core), result=digest(changed),
             indices=np.flatnonzero(core!=changed).astype(np.int64))
    result = tmp_path/"preview"
    gate = guided.build(out/"ct.tif", out/"labels.tif", proposal, result,
                        [7,7,3], [7,7,5], [7,7,11], list(ORIGIN), list(PITCH),
                        context=out/"context.tif", start=[MARGIN]*3, frame=out/"frame.json")
    assert gate["decision"] == "offer" and gate["placement"] == "bound locally"
    assert gate["frame_sha256"] == sha256((out/"frame.json").read_bytes()).hexdigest()
    assert gate["context_check"]["margin_zyx"] == [[MARGIN]*3]*2
    assert gate["context_check"]["original"] == digest(read(out/"context.tif"))
    info = json.loads((result/"view"/"review.json").read_bytes())
    assert (info["before"], info["after"], info["unknown"]) == (11, 5, 1)
    assert info["origin"] == list(ORIGIN) and info["offset_um"] == list(OFFSET)
