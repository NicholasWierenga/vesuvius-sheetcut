"""Build an offline SheetCut review or verify a downloaded selection decision."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import tifffile

from sheetcut.__main__ import digest, patch, save
from sheetcut.extract import select


HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_point(p, shape=None):
    return (isinstance(p, (list, tuple)) and len(p) == 3 and
            all(type(x) is int and x >= 0 and (shape is None or x < shape[k])
                for k, x in enumerate(p)))


def identity(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def guard(out, *inputs):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    parents = out.resolve().parents
    require(all(not p or p.resolve() not in parents for p in inputs), "Output inside an input")
    require(not any((p/name).exists() for p in parents
                    for name in (".zgroup", ".zarray", "zarr.json", "review.json", "changes.npz")),
            "Use an output outside source stores and reviews")


def _numeric_triple(value):
    return (isinstance(value, list) and len(value) == 3 and
            all(type(x) in (int, float) and np.isfinite(x) for x in value))


def _check_frame(path, data, report, origin, spacing, offset):
    """Establish local agreement, not independent verification of scan identity."""
    require(path is not None, "Bound placement requires the original --frame file.")
    content = Path(path).read_bytes()
    require(sha256(content).hexdigest() == data["frame_sha256"],
            "Frame digest differs. Supply the original frame for this review.")
    meta = json.loads(content)
    require(isinstance(meta, dict) and type(meta.get("schema")) is int and meta["schema"] == 1
            and meta.get("volume") == data["volume"]
            and checked_point(meta.get("shape")) and meta["shape"] == report["shape"]
            and meta.get("ct") == report["ct"] and meta.get("normalized") == report["normalized"]
            and checked_point(meta.get("origin_zyx")) and meta["origin_zyx"] == list(origin)
            and _numeric_triple(meta.get("voxel_um_zyx")) and meta["voxel_um_zyx"] == list(spacing)
            and _numeric_triple(meta.get("offset_um_zyx")) and meta["offset_um_zyx"] == list(offset),
            "Frame does not match this review. Check volume, source arrays, origin, spacing and offset.")


def gate_data(path, seed, report, origin, spacing, offset, *, frame=None, _manifest=None):
    if not path:
        require(frame is None, "A frame requires a matching bound gate.")
        return dict(decision="abstain", reason="No decision file supplied. Review only."), None
    raw = path.read_bytes()
    data = json.loads(raw)
    require(data["decision"] in ("offer", "abstain", "unchanged"), "Bad gate decision")
    reason = data["reason"]
    require(isinstance(reason, str) and reason.strip() and len(reason) <= 2048, "Bad gate reason")
    if data["decision"] == "offer":
        require("seed_zyx" in data and data.get("source") == report["normalized"]
                and data.get("ct") == report["ct"] and data.get("proposed_result") == report["result"],
                "Offer missing or mismatched source, CT, result or seed binding")
    for key in ("seed_zyx", "local_seed_zyx", "seed"):
        if key in data:
            require(checked_point(data[key]) and data[key] == list(seed), "Gate seed mismatch")
    gate = dict(decision=data["decision"], reason=reason)
    require(data.get("placement","unverified") in ("unverified","bound locally"),
            "Invalid placement status")
    require(data.get("frame_sha256") is None or isinstance(data["frame_sha256"],str),
            "Invalid frame reference")
    bound = data.get("placement") == "bound locally"
    require(bound or frame is None, "A frame requires a matching bound gate.")
    if bound:
        require(isinstance(data.get("volume"), str) and data["volume"].strip()
                and isinstance(data.get("frame_sha256"), str)
                and len(data["frame_sha256"]) == 64
                and all(c in "0123456789abcdef" for c in data["frame_sha256"]),
                "Bound placement requires a volume and a frame digest")
    for key, value in (("origin_zyx", origin), ("pitch_um_zyx", spacing), ("offset_um_zyx", offset)):
        if bound or key in data:
            valid = checked_point if key == "origin_zyx" else _numeric_triple
            require(valid(data.get(key)) and data[key] == list(value),
                    "Frame does not match this review. Check the crop origin, spacing and offset.")
    if bound:
        if _manifest is None:
            _check_frame(frame, data, report, origin, spacing, offset)
        else:
            # Receipt replay uses the checked build and its exact gate, never
            # an unverified claim in an arbitrary gate. consume also recomputes
            # the entire manifest and compares its ID to the saved choice.
            require(_manifest.get("gate", {}).get("frame_checked_at_build") is True
                    and _manifest.get("gate_sha256") == sha256(raw).hexdigest(),
                    "No matching frame check. Rebuild the review with the original --frame.")
        gate["frame_checked_at_build"] = True
    for key in ("placement","frame_sha256","context_check","scope","volume"):
        if key in data:
            gate[key] = data[key]
    for key in ("protect_zyx", "exclude_zyx"):
        if data.get(key) is not None:
            require(checked_point(data[key], report["shape"]), "Invalid local point " + key)
            gate[key] = data[key]
    return gate, sha256(raw).hexdigest()


def nearest_cut(mask, seed, voxel_um):
    """Use the first C-order point among physically tied candidate removals."""
    candidates = np.argwhere(mask)
    if not len(candidates):
        return None
    d = (candidates - seed) * np.asarray(voxel_um, dtype=np.float64)
    squared = (d*d).sum(axis=1)
    best = squared.min()
    tie = squared - best <= 1e-10 * max(1., best)
    return candidates[int(tie.argmax())].tolist()


def load_case(ct, labels, proposal, seed, origin, voxel_um, gate=None, offset_um=(0., 0., 0.),
              *, frame=None, _manifest=None):
    volume = tifffile.imread(ct, maxworkers=1)
    lab = tifffile.imread(labels, maxworkers=1)
    require(volume.ndim == 3 and min(volume.shape) >= 8 and max(volume.shape) <= 192 and
            lab.shape == volume.shape and volume.dtype == lab.dtype == np.uint8 and
            lab.max() <= 2, "Expected matching 8–192 voxel uint8 CT and normalized 0/1/2 labels")
    require(checked_point(seed, lab.shape) and checked_point(origin), "Bad ZYX seed or origin")
    require(len(voxel_um) == 3 and all(type(x) in (int, float) and
            np.isfinite(x) and x > 0 for x in voxel_um), "Bad ZYX spacing")
    require(len(offset_um) == 3 and all(type(x) in (int, float) and np.isfinite(x)
            for x in offset_um), "Bad source translation")
    report = json.loads((proposal/"report.json").read_text())
    require(report["schema"] == 1 and report["order"] == "ZYX" and
            report["shape"] == list(lab.shape) and digest(volume) == report["ct"] and
            digest(lab) == report["normalized"], "Proposal inputs differ")
    with np.load(proposal/"changes.npz", allow_pickle=False) as delta:
        edited = patch(lab, delta)
    cut = lab != edited
    require(digest(edited) == report["result"] and report["removed"] == int(cut.sum()),
            "Proposal result differs")
    before = select(lab, seed)
    removed_seed = bool(cut[tuple(seed)])
    after = np.zeros_like(before) if removed_seed else select(edited, seed)
    require(not np.any(after & ~before), "Deletion grew a selection")
    decision, gate_hash = gate_data(gate, seed, report, origin, voxel_um, offset_um,
                                   frame=frame, _manifest=_manifest)
    if removed_seed:
        detail = decision["reason"] if "context_check" in decision else ""
        decision.update(decision="abstain", reason=("The proposed cut removes the seed. "+detail).strip())
    elif np.array_equal(before, after) and decision["decision"] == "offer":
        decision.update(decision="unchanged", reason="No change to this seeded selection.")
    nearest = nearest_cut(cut & before, seed, voxel_um)
    before, after = before.astype(np.uint8), after.astype(np.uint8)
    info = dict(schema=1, shape=list(lab.shape), seed=list(seed), origin=list(origin),
                voxel_um=list(voxel_um), offset_um=list(offset_um), gate=decision, gate_sha256=gate_hash,
                ct=report["ct"], labels=report["normalized"], result=report["result"],
                before_digest=digest(before), after_digest=digest(after), nearest=nearest,
                before=int(before.sum()), after=int(after.sum()), cuts=int(cut.sum()),
                hit=int(cut[before > 0].sum()), unknown=int((lab == 2).sum()))
    info["review_id"] = identity(info)
    bits = before | (after << 1) | (cut.astype(np.uint8) << 2) | ((lab == 2).astype(np.uint8) << 3)
    return info, volume, bits


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def build(ct, labels, proposal, out, seed, origin, voxel_um, gate=None, offset_um=(0., 0., 0.),
          *, frame=None):
    frame = None if frame is None else Path(frame)
    guard(out, ct, labels, proposal, gate, frame)
    info, volume, bits = load_case(ct, labels, proposal, seed, origin, voxel_um, gate, offset_um,
                                   frame=frame)
    template = (HERE/"review_ui.html").read_text(encoding="utf-8")
    code = (HERE/"review.js").read_text(encoding="utf-8")
    payload = dict(info=info, ct=b64encode(volume.tobytes()).decode(),
                   flags=b64encode(bits.tobytes()).decode())
    blob = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    page = template.replace("/*APPLICATION*/", code).replace("/*PAYLOAD*/", blob)
    out.mkdir(parents=True, exist_ok=False)
    with (out/"index.html").open("x", encoding="utf-8", newline="\n") as f:
        f.write(page)
    write_json(out/"review.json", info)
    return info


def choice_frame(info, cursor):
    def source(point):
        return [i+base for i,base in zip(point,info["origin"])]

    frame = dict(shape=info["shape"], volume=info["gate"].get("volume"),
                 ct_digest=info["ct"], normalized_digest=info["labels"],
                 origin=info["origin"], voxel_um=info["voxel_um"], offset_um=info["offset_um"],
                 seed_zyx=info["seed"], seed_source_zyx=source(info["seed"]),
                 cursor_source_zyx=source(cursor), gate_sha256=info["gate_sha256"],
                 placement=info["gate"].get("placement","unverified"),
                 frame_sha256=info["gate"].get("frame_sha256"),
                 context_check=info["gate"].get("context_check"),
                 scope=info["gate"].get("scope","Clipped core only"),
                 selection_scope="Clipped core only", reason=info["gate"]["reason"],
                 keep_zyx=info["seed"], keep_source_zyx=source(info["seed"]))
    for role in ("protect", "exclude"):
        q = info["gate"].get(role+"_zyx")
        frame[role+"_zyx"] = q
        frame[role+"_source_zyx"] = None if q is None else source(q)
    return frame


def consume(ct, labels, proposal, review, decision, out, gate=None):
    guard(out, ct, labels, proposal, review, decision, gate)
    manifest = json.loads((review/"review.json").read_text(encoding="utf-8"))
    info, _, bits = load_case(ct, labels, proposal, manifest["seed"], manifest["origin"],
                              manifest["voxel_um"], gate, manifest["offset_um"], _manifest=manifest)
    require(manifest == info, "Different inputs or gate. Rebuild the review.")
    record = json.loads(decision.read_text(encoding="utf-8"))
    require(record["schema"] in (1,2) and record["review_id"] == info["review_id"] and
            checked_point(record["cursor_zyx"], info["shape"]), "Decision belongs to another review")
    frame = choice_frame(info, record["cursor_zyx"])
    if info["gate"].get("placement") == "bound locally":
        require(record["schema"] == 2, "A placed decision must include its original frame")
    if record["schema"] == 2 or any(k in record for k in frame):
        require(all(k in record and record[k] == v for k,v in frame.items()),
                "Choice frame or review marks differ")
    action = record["action"]
    require(action in ("accept", "reject", "undo"), "Unknown action")
    require(gate is not None and info["gate"]["decision"] == "offer",
            "Only an explicit offer can produce a decision")
    original = bits & 1
    choice = (bits >> 1) & 1 if action == "accept" else original
    expected = info["after_digest" if action == "accept" else "before_digest"]
    require(digest(choice) == expected == record["selection_digest"], "Wrong selection")
    out.mkdir(parents=True, exist_ok=False)
    # Selection exports are for local inspection only. No original surface is replaced.
    for name, data in (("selection", choice), ("undo", original), ("unknown", (bits >> 3) & 1)):
        path = out/(name + ".tif")
        save(path, data)
        require(np.array_equal(tifffile.imread(path, maxworkers=1), data), "TIFF readback failed")
    write_json(out/"receipt.json", dict(review_id=info["review_id"], action=action,
                                        selection_digest=expected, undo_digest=digest(original),
                                        seed=info["seed"], cursor_zyx=record["cursor_zyx"], **frame))
    return dict(action=action, selected=int(choice.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("build", "consume"):
        p = modes.add_parser(name)
        fields = ["ct","labels","proposal"] + (["review","decision"] if name == "consume" else [])
        for field in fields + ["out"]:
            p.add_argument(field, type=Path)
        p.add_argument("--gate", type=Path, required=name == "consume")
        if name == "build":
            p.add_argument("--frame", type=Path,
                           help="Original frame metadata file, required for a locally bound gate")
            p.add_argument("--offset-um", type=float, nargs=3, default=(0.,0.,0.), metavar=("Z","Y","X"))
            for flag, dtype in (("--seed", int), ("--origin", int), ("--voxel-um", float)):
                p.add_argument(flag, type=dtype, nargs=3, required=True, metavar=("Z","Y","X"))
    args = vars(parser.parse_args())
    command = build if args.pop("mode") == "build" else consume
    print(json.dumps(command(**args), indent=2))


if __name__ == "__main__":
    main()
