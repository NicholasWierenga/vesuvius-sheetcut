"""Review one local selection. Exports are always opt-in and never replace labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile

from viewer.polish import review
from sheetcut.__main__ import digest, patch
from sheetcut.extend import bounds
from sheetcut.forest import FULL
from continuity.readout.seams import seam_readout
from branch.protected.preview import marked_voxels


def read(path):
    return tifffile.imread(path, maxworkers=1)


def seed_check(shape, labels, keep, protect, exclude):
    if (protect is None) != (exclude is None):
        raise ValueError("Supply both the continuation and exclusion, or neither")
    marks = [keep] if protect is None else [keep, protect, exclude]
    for point in marks:
        if not review.checked_point(point, shape) or labels[tuple(point)] != 1:
            raise ValueError("Each mark must be an in-bounds class-1 voxel in ZYX order")
    if len(set(map(tuple, marks))) != len(marks):
        raise ValueError("Place distinct marks")
    return [tuple(p) for p in marks]


def margin_check(labels, attempted, original, post, seed, context, start):
    if context is None:
        if start is not None:
            raise ValueError("Missing outer volume")
        return None, "Outside paths unchecked."
    if start is None or context.ndim != 3 or context.dtype != np.uint8 or context.max() > 2:
        raise ValueError("Supply uint8 0/1/2 context and core start")
    core = bounds(context.shape, start, labels.shape)
    if not np.array_equal(context[core], labels):
        raise ValueError("Context does not contain this exact original volume")
    margins = np.array([start, np.array(context.shape)-start-np.array(labels.shape)])
    if margins.min() <= 0:
        raise ValueError("Context must extend past all six faces of the core")
    data = dict(origin_in_context_zyx=list(start), shape=list(context.shape),
                margin_zyx=margins.tolist(), original=digest(context))
    if not attempted.any() or attempted[seed]:
        return data, "No surviving cut pick to check."
    grown = context == 1
    grown[core][attempted] = False
    connected = ndi.label(grown, FULL)[0][core]
    picked = post == post[seed]
    added = (connected == connected[seed]) & ~picked
    sibling = int((added & original).sum())
    foreign = int((added & ~original).sum())
    data.update(rejoined_core_voxels=sibling, other_core_voxels=foreign)
    notes = []
    if sibling:
        notes.append(f"Bypass reaches {sibling:,} detached core voxels.")
    if foreign:
        notes.append(f"Outside route adds {foreign:,} voxels from other core components.")
    if not notes:
        notes.append("No extra core voxels reached in this margin. Wider paths unchecked.")
    return data, " ".join(notes)


def review_data(ct, labels, delta, keep, protect=None, exclude=None, context=None, start=None):
    if ct.shape != labels.shape or ct.ndim != 3 or min(ct.shape) < 8 or max(ct.shape) > 192:
        raise ValueError("Expected aligned 8 to 192 voxel boxes")
    if labels.dtype != np.uint8 or ct.dtype != np.uint8 or labels.max() > 2:
        raise ValueError("Use uint8 CT and normalized 0/1/2 labels")
    points = seed_check(labels.shape, labels, keep, protect, exclude)
    k = points[0]
    changed = patch(labels, delta)
    raw = ndi.label(labels == 1, FULL)[0]
    parent = raw == raw[k]
    attempted = (changed != labels) & parent
    post = ndi.label(parent & ~attempted, FULL)[0]
    decision = "abstain"
    if not attempted.any():
        decision, reason = "unchanged", "The proposal does not affect the selected component."
    elif len(points) == 1:
        reason = "Inspection only. Supply a continuation and exclusion to test a selection."
    else:
        _, p, x = points
        if not parent[p]:
            reason = "The continuation is not in the original selection."
        elif not parent[x]:
            decision, reason = "unchanged", "The excluded point is already separate. Keep the original."
        elif not all(post[q] for q in points):
            reason = "At least one mark is removed."
        elif post[k] != post[p]:
            reason = "The proposed seam disconnects the continuation."
        elif post[k] == post[x]:
            reason = "The excluded marker is still reachable."
        else:
            decision = "offer"
            reason = "Only the three marked points agree. Check for folds and unmarked neighbors."
    margin, warning = margin_check(labels, attempted, parent, post, k, context, start)
    patches = seam_readout(ct, labels, attempted, seed=keep)
    bright = sum(row["warning"] is True for row in patches)
    title = f"{bright} cut islands as bright as or brighter than nearby foreground. " if bright else ""
    if decision == "offer":
        reason = warning+" "+title+reason
    else:
        reason += " "+title+warning
    local = labels.copy()
    local[attempted] = 0
    gate = dict(decision=decision, reason=reason, source=digest(labels), ct=digest(ct),
                seed_zyx=list(keep), protect_zyx=protect, exclude_zyx=exclude,
                proposed_result=digest(local), context_check=margin, seams=patches,
                scope="Selection only within core. Manual decision required.")
    return gate, attempted


def build(ct_path, labels_path, proposal, out, keep, protect, exclude, origin, spacing,
          context=None, start=None, frame=None):
    review.guard(out, ct_path, labels_path, proposal, context, frame)
    if not review.checked_point(origin) or len(spacing) != 3 or not all(
            np.isfinite(s) and s > 0 for s in spacing):
        raise ValueError("Expected a nonnegative global origin and positive finite ZYX pitch")
    ct, labels = read(ct_path), read(labels_path)
    placement = "unverified"
    frame_hash = None
    offset = [0.,0.,0.]
    volume = None
    if frame is not None:
        document = Path(frame).read_bytes()
        meta = json.loads(document)
        frame_hash = sha256(document).hexdigest()
        volume = meta.get("volume")
        offset = meta.get("offset_um_zyx")
        if (type(meta.get("schema")) is not int or meta["schema"] != 1
                or not review.checked_point(meta.get("shape"))
                or not review.checked_point(meta.get("origin_zyx"))
                or not isinstance(meta.get("voxel_um_zyx"), list)
                or any(type(x) not in (int, float) for x in meta["voxel_um_zyx"])
                or meta.get("shape") != list(labels.shape)
                or meta.get("origin_zyx") != list(origin) or meta.get("voxel_um_zyx") != list(spacing)
                or meta.get("normalized") != digest(labels) or meta.get("ct") != digest(ct)
                or not isinstance(volume,str) or not volume.strip()
                or not isinstance(offset,list) or len(offset)!=3
                or not all(type(x) in (int,float) and np.isfinite(x) for x in offset)):
            raise ValueError("Frame mismatch. Check original ROI, volume and ZYX pitch.")
        placement = "bound locally"
    report = json.loads((proposal/"report.json").read_text(encoding="utf8"))
    if report.get("ct") != digest(ct) or report.get("normalized") != digest(labels):
        raise ValueError("The proposed CT or labels differ from the review arrays")
    with np.load(proposal/"changes.npz", allow_pickle=False) as delta:
        if (report.get("result") != str(delta["result"]) or report.get("schema") != 1
                or report.get("order") != "ZYX" or report.get("shape") != list(labels.shape)
                or report.get("removed") != len(delta["indices"])):
            raise ValueError("The proposal report does not match its change list")
        gate, mask = review_data(ct, labels, delta, keep, protect, exclude,
                                 read(context) if context else None, start)
    # Scope to the original seed component. Keep the full source arrays immutable.
    folder = out/"attempt"
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder/"changes.npz", source=gate["source"], result=gate["proposed_result"],
                        indices=np.flatnonzero(mask).astype(np.int64))
    review.write_json(folder/"report.json", dict(schema=1, order="ZYX", shape=list(labels.shape),
                      removed=int(mask.sum()), ct=gate["ct"], normalized=gate["source"],
                      result=gate["proposed_result"]))
    gate.update(origin_zyx=origin, pitch_um_zyx=spacing, original_proposal_sha=report["result"],
                placement=placement, frame_sha256=frame_hash, offset_um_zyx=offset, volume=volume)
    review.write_json(out/"decision.json", gate)
    info = review.build(ct_path, labels_path, folder, out/"view", keep, origin, spacing,
                        out/"decision.json",offset,frame=frame)
    print(gate["decision"], gate["reason"])
    print(f"Proposed preview {info['before']:,} to {info['after']:,} voxels. Open {out/'view'/'index.html'}")
    return gate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    a, b = modes.add_parser("build"), modes.add_parser("consume")
    for sub in (a,b):
        sub.add_argument("ct", type=Path)
        sub.add_argument("labels", type=Path)
    a.add_argument("proposal", type=Path)
    a.add_argument("directory", type=Path)
    for k in ("keep", "protect", "exclude", "origin", "core-start"):
        a.add_argument("--"+k, type=int, nargs=3, help="ZYX integer coordinates")
    a.add_argument("--from-vc", nargs=5, metavar=("FILE","GROUP","KEEP","PROTECT","EXCLUDE"))
    a.add_argument("--origin-json", type=Path)
    a.add_argument("--frame", type=Path, help="Original registered crop metadata and source digests")
    a.add_argument("--voxel-um", type=float, nargs=3, required=True)
    a.add_argument("--context", type=Path)
    b.add_argument("directory", type=Path)
    b.add_argument("choice", type=Path)
    b.add_argument("out", type=Path)
    x = p.parse_args()
    d = x.directory
    if x.mode == "build":
        if x.from_vc:
            if any((x.keep,x.protect,x.exclude,x.origin)) or not x.origin_json:
                a.error("--from-vc requires --origin-json instead of manual coordinates")
            file, group, k, r, n = x.from_vc
            roi = json.loads(x.origin_json.read_bytes())
            x.keep, x.protect, x.exclude = marked_voxels(json.loads(Path(file).read_bytes()),
                                              group,k,r,n,roi,read(x.labels).shape)
            x.origin = roi["origin_zyx"]
        elif x.keep is None or x.origin is None or x.origin_json:
            a.error("Supply --origin and --keep in ZYX order")
        build(x.ct,x.labels,x.proposal,d,x.keep,x.protect,x.exclude,x.origin,x.voxel_um,x.context,x.core_start,x.frame)
    else:
        result=review.consume(x.ct,x.labels,d/"attempt",d/"view",x.choice,x.out,d/"decision.json")
        gate=json.loads((d/"decision.json").read_text(encoding="utf8"))
        info=json.loads((d/"view"/"review.json").read_text(encoding="utf8"))
        record=json.loads(x.choice.read_text(encoding="utf8"))
        origin=info["origin"]
        points={k:gate.get(k) for k in ["seed_zyx","protect_zyx","exclude_zyx"]}
        points["cursor_zyx"]=record["cursor_zyx"]
        sources={k:[a+b for a,b in zip(v,origin)] for k,v in points.items() if v is not None}
        review.write_json(x.out/"placement.json",
            dict(shape=info["shape"],origin_zyx=origin,voxel_um_zyx=info["voxel_um"],
                 offset_um_zyx=info["offset_um"],volume=gate["volume"],frame_sha256=gate["frame_sha256"],
                 placement=gate["placement"],local_points=points,source_points=sources,
                 context_check=gate["context_check"],scope=gate["scope"],review_id=info["review_id"]))
        print(result)


if __name__=="__main__":
    main()
