"""Synthetic VC version-1 point collections on a shared voxel grid."""

import pytest

from branch.protected.preview import marked_voxels


SHAPE = (11, 13, 17)
GROUP = "07"
K, P, X = "001", "002", "003"


def sample():
    roi = dict(origin_zyx=[101, 201, 301], size=list(SHAPE), original_shape=[120, 230, 340])
    points = {
        K: dict(p=[303.5, 205.5, 103.5], wind_a=-1),
        P: dict(p=[306.5, 209.4, 108], wind_a=-1.0),
        X: dict(p=[314.1, 207, 106], wind_a=0),
    }
    doc = dict(vc_pointcollections_json_version="1", collections={GROUP: dict(points=points)})
    return doc, roi, points


def read(doc, roi, *ids):
    return marked_voxels(doc, GROUP, *(ids or (K, P, X)), roi, SHAPE)


def test_xyz_rounds_to_even_before_subtracting_odd_zyx_origin():
    doc, roi, _ = sample()
    assert read(doc, roi) == ([3, 5, 3], [7, 8, 5], [5, 6, 13])
    assert read(doc, roi, P, K, X) == ([7, 8, 5], [3, 5, 3], [5, 6, 13])


@pytest.mark.parametrize("ids", [
    (X, P, K), (K, X, P), (K, K, X), (K, P, P), ("1", P, X), (K, 2, X)
])
def test_reversed_roles_repeated_or_inexact_ids(ids):
    doc, roi, _ = sample()
    with pytest.raises(ValueError):
        read(doc, roi, *ids)


def test_three_marks_must_share_a_collection():
    doc, roi, points = sample()
    doc["collections"]["other"] = dict(points={P: points.pop(P)})
    with pytest.raises(ValueError):
        read(doc, roi)


@pytest.mark.parametrize("field,stale", [
    ("size", [17, 13, 11]), ("origin_zyx", [100, 200, 320]),
    ("original_shape", [111, 230, 340]), ("origin_zyx", [True, 201, 301])
])
def test_incompatible_grid_metadata(field, stale):
    doc, roi, _ = sample()
    roi[field] = stale
    with pytest.raises(ValueError):
        read(doc, roi)


@pytest.mark.parametrize("wind", [0, 5, False, "-1", 0.5, float("inf"), float("nan")])
def test_continuation_needs_the_same_integer_winding(wind):
    doc, roi, points = sample()
    points[P]["wind_a"] = wind
    with pytest.raises(ValueError):
        read(doc, roi)


@pytest.mark.parametrize("point", [
    [304, 206, 104], [300.5, 205, 105], [317.5, 205, 105], [306, 208, float("nan")]
])
def test_rounded_collision_out_of_bounds_or_nonfinite(point):
    doc, roi, points = sample()
    points[P]["p"] = point
    with pytest.raises(ValueError):
        read(doc, roi)

