"""Synthetic review_data checks. Use the standalone kit root."""
from itertools import permutations
import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from guided import review_data
from sheetcut.__main__ import digest

K = (2, 2, 4)
P = (2, 10, 7)
X = (8, 2, 4)
CUT = (5, 6, 5)
IGNORED = (5, 6, 6)
OTHER = (2, 4, 12)
PAD = ((2, 3), (1, 2), (3, 1))
START = [2, 1, 3]
FULL = np.ones((3, 3, 3), bool)


def scene():
    """Two joined planes and an independent line, all touching the low Y face."""
    lab = np.zeros((12, 13, 15), np.uint8)
    lab[[2, 8], :, 2:9] = 1
    lab[3:8, 6, 5] = 1
    lab[IGNORED] = 2
    lab[2, :, 12] = 1
    ct = np.full_like(lab, 80)
    ct[CUT] = 180
    ct[IGNORED] = 255
    return ct, lab


def proposal(lab, *points):
    after = lab.copy()
    for q in points:
        after[q] = 0
    return dict(source=digest(lab), result=digest(after),
                indices=np.flatnonzero(lab != after).astype(np.int64))


def test_single_seed_inspection_only_is_clipped_and_inputs_immutable():
    ct, lab = scene()
    d = proposal(lab, CUT, OTHER)
    local = lab.copy()
    local[CUT] = 0
    for a in (ct, lab, d["indices"]):
        a.flags.writeable = False
    gate, mask = review_data(ct, lab, d, K)
    assert gate["decision"] == "abstain"
    assert "inspection" in gate["reason"].lower()
    assert gate["context_check"] is None
    assert gate["protect_zyx"] is gate["exclude_zyx"] is None
    assert gate["seed_zyx"] == list(K)
    assert mask.dtype == bool and np.array_equal(mask, local != lab)
    assert gate["source"] == digest(lab) and gate["ct"] == digest(ct)
    assert gate["proposed_result"] == digest(local) != d["result"]
    assert not mask[IGNORED] and not mask[OTHER]
    seam, = gate["seams"]
    assert seam["n_ignored"] == 1 and seam["n_retained"] == 2
    assert seam["warning"] is True and seam["median_retained"] == 80
    json.dumps(gate, allow_nan=False)


@pytest.mark.parametrize("marks", list(permutations((K, P, X))))
def test_all_marker_orders(marks):
    ct, lab = scene()
    gate, attempted = review_data(ct, lab, proposal(lab, CUT), *marks)
    # K and P can exchange roles. Any permutation promoting X disconnects
    # the two protected marks, or places the exclusion in the kept pick.
    assert gate["decision"] == ("offer" if marks[2] == X else "abstain")
    assert tuple(gate["seed_zyx"]) == marks[0]
    assert tuple(gate["protect_zyx"]) == marks[1]
    assert tuple(gate["exclude_zyx"]) == marks[2]
    assert attempted.sum() == 1 and attempted[CUT]
    if gate["decision"] == "offer":
        assert "bright" in gate["reason"].lower()
        assert "unchecked" in gate["reason"].lower()


@pytest.mark.parametrize("delete", [K, P, X])
def test_removed_marker_cannot_be_offered(delete):
    ct, lab = scene()
    gate, attempted = review_data(ct, lab, proposal(lab, CUT, delete), K, P, X,
                                  context=np.pad(lab, PAD), start=START)
    assert gate["decision"] == "abstain" and attempted[delete]
    assert "removed" in gate["reason"].lower()
    if delete == K:
        assert "rejoined_core_voxels" not in gate["context_check"]


@pytest.mark.parametrize("marks,status", [
    ((K, OTHER, X), "abstain"),
    ((K, P, OTHER), "unchanged"),
    ((K, (8, 9, 6), X), "abstain"),
    ((K, P, (2, 3, 4)), "abstain"),
])
def test_wrong_side_and_outside_parent(marks, status):
    ct, lab = scene()
    gate, _ = review_data(ct, lab, proposal(lab, CUT), *marks)
    assert gate["decision"] == status


@pytest.mark.parametrize("points", [(), (OTHER,)])
def test_no_edit_to_keep_parent_is_unchanged(points):
    ct, lab = scene()
    gate, mask = review_data(ct, lab, proposal(lab, *points), K, P, X)
    assert gate["decision"] == "unchanged" and not mask.any()
    assert gate["proposed_result"] == digest(lab)
    assert not gate["seams"]


@pytest.mark.parametrize("marks", [
    (IGNORED, P, X), (K, IGNORED, X), (K, P, IGNORED),
    (K, P, None), (K, None, X), (K, K, X), (X, P, X), (K, P, P),
    (K, (-1, 4, 7), X), (K, (4, 4, 4), X), (K, P, (True, 2, 4)),
])
def test_invalid_clicks_fail_closed(marks):
    ct, lab = scene()
    with pytest.raises(ValueError):
        review_data(ct, lab, proposal(lab, CUT), *marks)


@pytest.mark.parametrize("fault", ["ignore", "source", "result", "duplicate"])
def test_untrusted_proposal_rejected_before_parent_clipping(fault):
    ct, lab = scene()
    d = proposal(lab, CUT)
    if fault == "ignore":
        d = proposal(lab, CUT, IGNORED)
    elif fault == "duplicate":
        d["indices"] = np.repeat(d["indices"], 2)
    else:
        d[fault] = "0"*64
    with pytest.raises(ValueError):
        review_data(ct, lab, d, K, P, X)


def test_context_bypass_and_outside_component_are_distinguished():
    ct, lab = scene()
    d = proposal(lab, CUT, OTHER)
    orig = np.pad(lab, PAD)
    gate0, mask0 = review_data(ct, lab, d, K, P, X, context=orig, start=START)
    record = gate0["context_check"]
    assert record["original"] == digest(orig)
    assert record["margin_zyx"] == [[2, 1, 3], [3, 2, 1]]
    assert record["rejoined_core_voxels"] == record["other_core_voxels"] == 0
    # Run through the first exterior Y slice, parallel to the face.
    z, y, x = START
    ctx = orig.copy()
    ctx[z+2:z+9, y-1, x+4] = 1
    ctx[z+2, y-1, x+4:x+13] = 1
    ctx.flags.writeable = False
    gate, mask = review_data(ct, lab, d, K, P, X, context=ctx, start=START)
    assert gate["decision"] == gate0["decision"] == "offer"
    assert gate["proposed_result"] == gate0["proposed_result"] and np.array_equal(mask, mask0)
    rec = gate["context_check"]
    assert rec["original"] == digest(ctx) != record["original"]
    assert rec["rejoined_core_voxels"] == 13*7 + 2  # opposite plane + two pillar voxels
    assert rec["other_core_voxels"] == 13  # outside the attempted parent
    assert "bypass" in gate["reason"].lower() and "other core" in gate["reason"].lower()
    # Interrupt the exterior return with an unknown, leaving the side connection.
    blocked = ctx.copy()
    blocked[z+5, y-1, x+4] = 2
    gate, _ = review_data(ct, lab, d, K, P, X, context=blocked, start=START)
    assert gate["context_check"]["rejoined_core_voxels"] == 0
    assert gate["context_check"]["other_core_voxels"] == 13


@pytest.mark.parametrize("missing", [None, *range(6)])
def test_same_size_and_each_uncovered_face_are_rejected(missing):
    ct, lab = scene()
    # The exact original labels are present in every case, so a failure of
    # registration cannot accidentally satisfy the margin check.
    pad = np.zeros((3, 2), int)
    if missing is not None:
        pad.fill(1)
        pad.flat[missing] = 0
    with pytest.raises(ValueError, match="six faces"):
        review_data(ct, lab, proposal(lab, CUT), K, P, X,
                    context=np.pad(lab, pad), start=pad[:,0].tolist())


@pytest.mark.parametrize("edits", [(), (K,), (CUT,), (OTHER,)])
def test_one_mark_is_never_an_offer_even_with_valid_context(edits):
    ct, lab = scene()
    gate, _ = review_data(ct, lab, proposal(lab, *edits), K,
                          context=np.pad(lab, PAD), start=START)
    assert gate["decision"] in ("unchanged", "abstain")
    # Geometry review_data receives only a local point, no source frame.
    assert gate["protect_zyx"] is gate["exclude_zyx"] is None


def test_invalid_context_or_wrong_core_rejected():
    ct, lab = scene()
    ctx = np.pad(lab, PAD)
    altered = ctx.copy()
    altered[tuple(a+b for a,b in zip(START, IGNORED))] = 0
    for volume, start in [(None, START), (ctx, None), (ctx, (0, 1, 3)), (ctx, (-1, 1, 3)),
                          (ctx.astype(np.uint16), START), (altered, START), (ctx[0], START)]:
        with pytest.raises(ValueError):
            review_data(ct, lab, proposal(lab, CUT), K, P, X, context=volume, start=start)


def test_geometric_false_exclusion_on_continuous_hairpin():
    ct, lab = scene()
    lab[3:8, 6, 5] = 0
    lab[3:8, :, 8] = 1
    # This full return wall connects opposite arms of the same strip.
    arm = [(2, 2, x) for x in range(4, 9)]
    arm += [(z, 2, 8) for z in range(3, 9)]
    arm += [(8, 2, x) for x in range(7, 3, -1)]
    assert arm[0] == K and arm[-1] == X and all(lab[q] == 1 for q in arm)
    assert (np.abs(np.diff(arm, axis=0)).sum(1)==1).all()
    d = proposal(lab, *((5, y, 8) for y in range(lab.shape[1])))
    gate, mask = review_data(ct, lab, d, K, P, X)
    assert gate["decision"] == "offer" and "fold" in gate["reason"].lower()
    assert sum(mask[q] for q in arm) == 1
    post = ndi.label((lab == 1) & ~mask, FULL)[0]
    assert post[K] == post[P] != post[X] and post[K] and post[X]
