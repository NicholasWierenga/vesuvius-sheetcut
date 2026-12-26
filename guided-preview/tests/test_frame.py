"""Frame and margin contract tests for the guided three-point preview.

Only local synthetic fixtures are used.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import tifffile

import guided
from sheetcut.__main__ import digest

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def image(path, array):
    tifffile.imwrite(path, array, photometric="minisblack", metadata={"axes":"ZYX"})
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame(ct, lab, origin, pitch, offset):
    return dict(schema=1, origin_zyx=origin, voxel_um_zyx=pitch, shape=list(lab.shape),
                ct=digest(ct), normalized=digest(lab), volume="PHerc0139/20250728140407",
                offset_um_zyx=offset)


@pytest.fixture
def sample(tmp_path):
    ct = np.arange(9*10*11, dtype=np.uint16).astype(np.uint8).reshape(9,10,11)
    lab = np.zeros_like(ct)
    lab[4,4,1:10] = 1
    changed = lab.copy()
    changed[4,4,5] = 0
    lab[2,4,7] = changed[2,4,7] = 2
    proposal = tmp_path/"proposal"
    proposal.mkdir()
    np.savez_compressed(proposal/"changes.npz",source=digest(lab),result=digest(changed),
                        indices=np.flatnonzero(lab!=changed).astype(np.int64))
    write(proposal/"report.json",dict(schema=1,shape=list(lab.shape),order="ZYX",removed=1,ct=digest(ct),normalized=digest(lab),result=digest(changed)))
    origin, pitch = [9,21,35], [8.4,9.1,10.8]
    args = dict(ct_path=image(tmp_path/"ct.tif",ct),labels_path=image(tmp_path/"labels.tif",lab),
                proposal=proposal, out=tmp_path/"preview", keep=[4,4,2],protect=[4,4,4],
                exclude=[4,4,8], origin=origin, spacing=pitch,
                frame=write(tmp_path/"frame.json",frame(ct,lab,origin,pitch,[0.,0.,0.])))
    return args,ct,lab


def no_offer(args):
    with pytest.raises(ValueError):
        guided.build(**args)
    assert not (args["out"]/"view/review.json").exists()
    assert not (args["out"]/"decision.json").exists()


@pytest.mark.parametrize("field,new",[
    ("origin",[9,21,36]),("origin",[21,9,35]),("spacing",[8.4,9.2,10.8]),
    ("spacing",[9.1,8.4,10.8])])
def test_manual_frame_disagreement(sample,field,new):
    args,_,_=sample
    args[field]=new
    no_offer(args)


@pytest.mark.parametrize("key",["ct","normalized","shape"])
def test_stale_frame(sample,key):
    args,ct,lab=sample
    info=read_json(args["frame"])
    info[key]=([9,10,12] if key=="shape" else digest(np.roll(ct if key=="ct" else lab,1,axis=0)))
    write(args["frame"],info)
    no_offer(args)


@pytest.mark.parametrize("name",["ct_path","labels_path"])
def test_stale_source_file(sample,name):
    args,ct,lab=sample
    src=ct if name=="ct_path" else lab
    src[0,0,0] ^= np.uint8(1)
    image(args[name],src)
    no_offer(args)


def test_missing_frame_must_be_visible(sample):
    args,_,_=sample
    args.pop("frame")
    gate=guided.build(**args)
    assert "unverified" in str(gate["placement"]).lower()
    assert not gate.get("frame_sha256")
    assert gate["context_check"] is None
    screen=read_json(args["out"]/"view/review.json")
    assert "unverified" in json.dumps(screen["gate"]).lower()


def test_full_frame_and_context(sample,tmp_path):
    args,_,lab=sample
    pads=((1,4),(2,5),(3,6))
    context=np.pad(lab,pads)
    args.update(context=image(tmp_path/"context.tif",context),start=[1,2,3])
    gate=guided.build(**args)
    assert gate["decision"]=="offer"
    assert gate["frame_sha256"]==sha256(args["frame"].read_bytes()).hexdigest()
    assert gate["placement"] and "unverified" not in str(gate["placement"]).lower()
    assert gate["origin_zyx"]==args["origin"] and gate["pitch_um_zyx"]==args["spacing"]
    check=gate["context_check"]
    assert check["margin_zyx"]==[[1,2,3],[4,5,6]]
    assert check["original"]==digest(context)
    assert check["rejoined_core_voxels"]==check["other_core_voxels"]==0
    view=read_json(args["out"]/"view/review.json")
    assert view["origin"]==args["origin"] and view["voxel_um"]==args["spacing"]
    assert view["gate_sha256"]==sha256((args["out"]/"decision.json").read_bytes()).hexdigest()


def test_context_equal_to_core(sample):
    args,_,_=sample
    args.update(context=args["labels_path"],start=[0,0,0])
    no_offer(args)


@pytest.mark.parametrize("axis,side",[(k,j) for k in range(3) for j in (0,1)])
def test_missing_context_face(sample,tmp_path,axis,side):
    args,_,lab=sample
    pads=np.full((3,2),2,dtype=int)
    pads[axis,side]=0
    args.update(context=image(tmp_path/"partial.tif",np.pad(lab,pads)),start=pads[:,0].tolist())
    no_offer(args)


def test_context_with_stale_core(sample,tmp_path):
    args,_,lab=sample
    larger=np.pad(lab,2)
    larger[2,2,2]=1
    args.update(context=image(tmp_path/"mismatch.tif",larger),start=[2]*3)
    no_offer(args)


@pytest.mark.parametrize("role",["keep","protect","exclude"])
def test_ignored_voxel_mark(sample,role):
    args,_,lab=sample
    assert lab[2,4,7]==2
    args[role]=[2,4,7]
    no_offer(args)


@pytest.mark.parametrize("field,value",[
    ("schema",2),("volume"," "),("offset_um_zyx",[1.0,2.0]),
    ("offset_um_zyx",[0.,float("nan"),0.]),("origin_zyx",[35,21,9])])
def test_bad_frame(sample,field,value):
    args,_,_=sample
    frame_data=read_json(args["frame"])
    frame_data[field]=value
    write(args["frame"],frame_data)
    no_offer(args)


def cli(monkeypatch,*words):
    monkeypatch.setattr(sys,"argv",["guided.py",*map(str,words)])
    guided.main()


def build_cli(args,monkeypatch,ctx,origin,pitch,ctx_start):
    cli(monkeypatch,"build",args["ct_path"],args["labels_path"],args["proposal"],args["out"],
        "--keep",*args["keep"],"--protect",*args["protect"],"--exclude",*args["exclude"],
        "--origin",*origin,"--voxel-um",*pitch,"--frame",args["frame"],
        "--context",ctx,"--core-start",*ctx_start)


def manual_choice(info):
    def source(local):
        return [a+b for a,b in zip(local,info["origin"])]
    gate=info["gate"]
    cursor=[4,4,5]
    choice=dict(schema=2,review_id=info["review_id"],action="accept",cursor_zyx=cursor,
                shape=info["shape"],volume=gate["volume"],
                ct_digest=info["ct"],normalized_digest=info["labels"],
                cursor_source_zyx=source(cursor),origin=info["origin"],voxel_um=info["voxel_um"],
                offset_um=info["offset_um"],seed_zyx=info["seed"],seed_source_zyx=source(info["seed"]),
                gate_sha256=info["gate_sha256"],selection_digest=info["after_digest"],
                selection_scope="Clipped core only",reason=gate["reason"],
                keep_zyx=info["seed"],keep_source_zyx=source(info["seed"]))
    for name in ("placement","frame_sha256","context_check","scope"):
        choice[name]=gate[name]
    for name in ("protect","exclude"):
        local=gate[name+"_zyx"]
        choice[name+"_zyx"]=local
        choice[name+"_source_zyx"]=source(local)
    return choice


def test_cli_and_reject_stale_choice(sample,tmp_path,monkeypatch):
    # Synthetic only. Never apply a choice to a real source.
    args,ct,lab=sample
    offset=[-13.5,24.,9.]
    write(args["frame"],frame(ct,lab,args["origin"],args["spacing"],offset))
    ctx=image(tmp_path/"context.tif",np.pad(lab,2))
    for coord,pitch in ((args["origin"][::-1],args["spacing"]),(args["origin"],args["spacing"][::-1])):
        with pytest.raises(ValueError,match="Frame mismatch"):
            build_cli(args,monkeypatch,ctx,coord,pitch,[2]*3)
    with pytest.raises(ValueError,match="six faces"):
        build_cli(args,monkeypatch,args["labels_path"],args["origin"],args["spacing"],[0]*3)
    assert not args["out"].exists()
    build_cli(args,monkeypatch,ctx,args["origin"],args["spacing"],[2]*3)
    gate=read_json(args["out"]/"decision.json")
    info=read_json(args["out"]/"view/review.json")
    assert gate["placement"]==info["gate"]["placement"]=="bound locally"
    assert info["offset_um"]==gate["offset_um_zyx"]==offset
    choice=manual_choice(info)
    note=tmp_path/"choice.json"
    out=tmp_path/"result"
    run=lambda:cli(monkeypatch,"consume",args["ct_path"],args["labels_path"],args["out"],note,out)
    for k,v in (("origin",[9,21,36]),("frame_sha256","f"*64),
                ("placement","unverified"),("context_check",None),
                ("volume","unrelated"),("shape",[11,10,9]),("ct_digest",None),("protect_source_zyx",[13,25,40])):
        write(note,{**choice,k:v})
        with pytest.raises(ValueError):
            run()
        assert not out.exists()
    write(note,choice)
    moved=lab.copy()
    moved[0,0,0]=1
    image(args["labels_path"],moved)
    with pytest.raises(ValueError):
        run()
    assert not out.exists()
    image(args["labels_path"],lab)
    run()
    saved=read_json(out/"placement.json")
    assert saved["frame_sha256"]==sha256(args["frame"].read_bytes()).hexdigest()
    assert saved["origin_zyx"]==args["origin"] and saved["offset_um_zyx"]==offset
    assert saved["voxel_um_zyx"]==args["spacing"]
    assert saved["source_points"]=={"seed_zyx":[13,25,37],"protect_zyx":[13,25,39],
                                    "exclude_zyx":[13,25,43],"cursor_zyx":[13,25,40]}
    assert saved["context_check"]==gate["context_check"]
    selected=np.zeros_like(lab)
    selected[4,4,1:5]=1
    assert np.array_equal(guided.read(out/"selection.tif"),selected)
    assert np.array_equal(guided.read(out/"undo.tif"),lab==1)
    assert np.array_equal(guided.read(out/"unknown.tif"),lab==2)
    assert np.array_equal(guided.read(args["labels_path"]),lab)


@pytest.mark.parametrize("key", ["schema", "shape", "order", "result", "removed", "ct", "normalized"])
def test_incomplete_change_report(sample, key):
    args, _, _ = sample
    path = args["proposal"] / "report.json"
    report = read_json(path)
    del report[key]
    write(path, report)
    no_offer(args)
    assert not args["out"].exists()


@pytest.mark.parametrize("field", ["schema", "origin_zyx", "voxel_um_zyx"])
def test_boolean_as_number(sample, field):
    args, _, _ = sample
    doc = read_json(args["frame"])
    if field == "schema":
        doc[field] = True
    else:
        key = "origin" if field == "origin_zyx" else "spacing"
        args[key][0] = 1
        doc[field][0] = True
    write(args["frame"], doc)
    no_offer(args)
    assert not args["out"].exists()
