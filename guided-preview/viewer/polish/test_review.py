import base64
import json
from pathlib import Path
import re

import numpy as np
import pytest
import tifffile

from viewer.polish.review import build, consume
from sheetcut.__main__ import digest, save


def fixture(tmp_path, decision="offer", remove="bridge"):
    ct, labels, proposal = tmp_path/"ct.tif", tmp_path/"labels.tif", tmp_path/"proposal"
    seed = [4,5,2]
    lab = np.zeros((9,11,15),np.uint8)
    lab[:,:,2] = lab[:,:,12] = 1
    lab[4,5,3:12] = 1
    lab[0]=2
    arr = np.arange(lab.size,dtype=np.uint8).reshape(lab.shape)
    save(ct,arr)
    save(labels,lab)
    candidate = lab.copy()
    if remove == "bridge":
        candidate[4,5,7] = 0
    elif remove == "seed":
        candidate[tuple(seed)] = 0
    elif remove == "unknown":
        candidate[0,1,1] = 0
    proposal.mkdir()
    np.savez(proposal/"changes.npz",indices=np.flatnonzero(candidate!=lab).astype(np.int64),
             source=digest(lab),result=digest(candidate))
    report = dict(schema=1,order="ZYX",ct=digest(arr),normalized=digest(lab),
                  result=digest(candidate),removed=int((candidate!=lab).sum()),shape=list(lab.shape))
    (proposal/"report.json").write_text(json.dumps(report))
    gate = tmp_path/"gate.json"
    gate.write_text(json.dumps(dict(seed_zyx=seed,decision=decision,
        source=report["normalized"],ct=report["ct"],proposed_result=report["result"],
        reason="Inspect bridge </script><script>danger()</script>")))
    return (ct,labels,proposal,tmp_path/"review"), dict(seed=seed,origin=[10,20,30],
            voxel_um=[9.,3.,2.],gate=gate)


def action(tmp_path, info, name):
    path = tmp_path/(name+".json")
    path.write_text(json.dumps(dict(schema=1,review_id=info["review_id"],action=name,
        cursor_zyx=info["seed"],
        selection_digest=info["after_digest" if name == "accept" else "before_digest"])))
    return path


def test_offline_roundtrip(tmp_path):
    inputs, opts = fixture(tmp_path)
    before = [p.read_bytes() for p in inputs[:2]]
    info = build(*inputs,**opts)
    assert info["nearest"] == [4,5,7] and info["hit"] == 1
    page = (inputs[-1]/"index.html").read_text(encoding="utf-8")
    assert page.count("</script>") == 2 and "<script>danger()" not in page
    assert "/*APPLICATION*/" not in page and "/*PAYLOAD*/" not in page
    assert not re.search(r'<(?:img|script|link).*?(?:src|href)="',page)
    raw = json.loads(re.search(r'application/json">(.+?)</script>',page).group(1))
    assert raw["info"] == info
    assert base64.b64decode(raw["ct"]) == tifffile.imread(inputs[0]).tobytes()
    bits = np.frombuffer(base64.b64decode(raw["flags"]),dtype=np.uint8).reshape(info["shape"])
    assert np.all(bits[0] == 8) and bits[4,5,7] == 5
    assert bits[4,5,2] == 3 and bits[4,5,12] == 1
    assert info["before"] == 185 and info["after"] == 92
    for key in ("accept","reject","undo"):
        decision = action(tmp_path,info,key)
        out = tmp_path/key
        consume(*inputs,decision,out,gate=opts["gate"])
        assert np.array_equal(tifffile.imread(out/"selection.tif"),
                              bits >> (1 if key=="accept" else 0) & 1)
        assert np.array_equal(tifffile.imread(out/"undo.tif"),bits & 1)
        assert np.array_equal(tifffile.imread(out/"unknown.tif"),bits >> 3 & 1)
        with pytest.raises(FileExistsError):
            consume(*inputs,decision,out,gate=opts["gate"])
    with pytest.raises(FileExistsError):
        build(*inputs,**opts)
    assert before == [p.read_bytes() for p in inputs[:2]]


@pytest.mark.parametrize("decision,remove",[
    ("abstain","bridge"),("unchanged","bridge"),("offer","seed"),("offer","none"),
    ("missing","bridge")])
def test_refuse_view_only(tmp_path,decision,remove):
    inputs, opts = fixture(tmp_path,decision,remove)
    if decision == "missing":
        opts["gate"] = None
    info = build(*inputs,**opts)
    assert info["gate"]["decision"] != "offer"
    with pytest.raises(ValueError):
        consume(*inputs,action(tmp_path,info,"accept"),tmp_path/"out",gate=opts["gate"])
    assert not (tmp_path/"out").exists()


def test_stale_and_unsafe_inputs(tmp_path):
    inputs, opts = fixture(tmp_path)
    gate = opts["gate"]
    info = build(*inputs,**opts)
    record = action(tmp_path,info,"accept")
    out = tmp_path/"out"
    with pytest.raises(ValueError):
        consume(*inputs,record,out)
    with pytest.raises(ValueError):
        consume(*inputs,record,inputs[2]/"child",gate=gate)
    data = json.loads(record.read_text())
    data["review_id"] = "bogus"
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        consume(*inputs,record,out,gate=gate)
    record = action(tmp_path,info,"accept")
    gate.write_text(gate.read_text()+" ")
    with pytest.raises(ValueError):
        consume(*inputs,record,out,gate=gate)
    g = json.loads(gate.read_text())
    g["seed_zyx"] = [4,6,2]
    gate.write_text(json.dumps(g))
    with pytest.raises(ValueError,match="seed"):
        consume(*inputs,record,out,gate=gate)
    arr = tifffile.imread(inputs[0])
    arr[1,1,1] = 0
    tifffile.imwrite(inputs[0],arr)
    with pytest.raises(ValueError,match="inputs"):
        consume(*inputs,record,out,gate=gate)
    assert not out.exists()


def test_protected_delta(tmp_path):
    inputs, opts = fixture(tmp_path,remove="unknown")
    with pytest.raises(ValueError,match="protected"):
        build(*inputs,**opts)
    assert not inputs[-1].exists()


@pytest.mark.parametrize("key",["seed_zyx","source","ct","proposed_result"])
def test_require_bound_offer(tmp_path, key):
    inputs, opts = fixture(tmp_path)
    g = opts["gate"]
    obj = json.loads(g.read_text())
    obj.pop(key)
    g.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="binding"):
        build(*inputs,**opts)
    obj[key] = "wrong"
    g.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        build(*inputs,**opts)
    assert not inputs[-1].exists()


@pytest.mark.parametrize("mode", ["bridge", "seed"])
def test_review_points(tmp_path,mode):
    inputs,opts = fixture(tmp_path,remove=mode)
    gate = opts["gate"]
    data = json.loads(gate.read_text())
    data.update(protect_zyx=[2,3,2],exclude_zyx=[4,5,12])
    gate.write_text(json.dumps(data))
    info = build(*inputs,**opts)
    for key in ("protect_zyx","exclude_zyx"):
        assert info["gate"][key] == data[key]
    if mode == "seed":
        assert info["gate"]["decision"] == "abstain"
    else:
        record = action(tmp_path,info,"accept")
        result = consume(*inputs,record,tmp_path/"result",gate=gate)
        assert result == dict(action="accept",selected=92)
        data["protect_zyx"] = [3,3,2]
        gate.write_text(json.dumps(data))
        with pytest.raises(ValueError,match="gate"):
            consume(*inputs,record,tmp_path/"stale",gate=gate)


@pytest.mark.parametrize("key,point",[
    ("protect_zyx", [9,0,0]), ("exclude_zyx", [0,0,15]),
    ("protect_zyx", [-1,0,0]), ("exclude_zyx", [1,True,2])])
def test_refuse_invalid_review_points(tmp_path,key,point):
    inputs, opts = fixture(tmp_path)
    gate = opts["gate"]
    data = json.loads(gate.read_text())
    data[key] = point
    gate.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="local point"):
        build(*inputs,**opts)
    assert not inputs[-1].exists()


def test_c_order_tie():
    from viewer.polish.review import nearest_cut
    mask = np.zeros((128,)*3, bool)
    mask[68,76,83] = mask[68,73,82] = True
    assert nearest_cut(mask,[72,77,75],[9.362]*3) == [68,73,82]


def test_choice_frame(tmp_path):
    from viewer.polish.review import choice_frame
    inputs, opts = fixture(tmp_path)
    gate = opts["gate"]
    d = json.loads(gate.read_text())
    d.update(protect_zyx=[1,2,2],exclude_zyx=[1,9,12],placement="bound locally",
             context_check={"rejoined_core_voxels":6376,"other_core_voxels":5},
             scope="Local test",origin_zyx=opts["origin"],
             pitch_um_zyx=opts["voxel_um"],offset_um_zyx=[0,0,0],volume="example")
    from hashlib import sha256
    frame = tmp_path/"frame.json"
    frame.write_text(json.dumps(dict(schema=1,shape=[9,11,15],origin_zyx=opts["origin"],
                                voxel_um_zyx=opts["voxel_um"],offset_um_zyx=[0,0,0],
                                volume="example",ct=d["ct"],normalized=d["source"])))
    d["frame_sha256"] = sha256(frame.read_bytes()).hexdigest()
    opts["frame"] = frame
    gate.write_text(json.dumps(d))
    info = build(*inputs,**opts)
    path = action(tmp_path,info,"accept")
    meta = choice_frame(info,info["seed"])
    data = dict(json.loads(path.read_text()),schema=2,**meta)
    path.write_text(json.dumps(data))
    consume(*inputs,path,tmp_path/"good",gate=gate)
    receipt = json.loads((tmp_path/"good/receipt.json").read_text())
    assert receipt["protect_source_zyx"] == [11,22,32]
    for key in ("context_check","scope","frame_sha256","placement"):
        assert receipt[key] == info["gate"][key] == d[key]
    assert receipt["selection_scope"] == "Clipped core only"
    for key in meta:
        bad = data.copy()
        bad.pop(key)
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError,match="frame"):
            consume(*inputs,path,tmp_path/"bad",gate=gate)
    assert not (tmp_path/"bad").exists()


if __name__ == "__main__":
    # A positive gate fixture for exercising the interface on artificial labels only.
    import sys
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    inputs, opts = fixture(folder)
    data = json.loads(opts["gate"].read_text())
    data["reason"] = "Synthetic exercise. Inspect both sides of the one-voxel bridge."
    opts["gate"].write_text(json.dumps(data))


@pytest.mark.parametrize("field,value", [
    ("origin_zyx", [30,20,10]), ("pitch_um_zyx",[9,1,2]),
    ("offset_um_zyx",[1,0,0]), ("frame_sha256",None), ("volume",None)])
def test_reject_wrong_binding(tmp_path, field, value):
    inputs, opts = fixture(tmp_path)
    gate = opts["gate"]
    record = json.loads(gate.read_text())
    record.update(placement="bound locally", frame_sha256="a"*64, volume="example",
                  origin_zyx=opts["origin"], pitch_um_zyx=opts["voxel_um"], offset_um_zyx=[0,0,0])
    record[field] = value
    gate.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        build(*inputs, **opts)
    assert not inputs[-1].exists()
