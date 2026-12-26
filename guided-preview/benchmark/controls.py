"""Three-marker watershed controls for the matched continuation benchmark.

Only foreground geometry is used. A refusal returns the original connected
selection, including any leakage. The control does not modify its input.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


_FULL = np.ones((3, 3, 3), bool)


def _point(point, shape):
    try:
        coords = tuple(point)
    except TypeError as exc:
        raise ValueError("Expected integer ZYX coordinates") from exc
    if len(coords) != 3 or any(
        isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
        or not 0 <= i < n for i, n in zip(coords, shape)
    ):
        raise ValueError("Expected integer ZYX coordinates inside the evaluation box")
    return tuple(map(int, coords))


class WatershedBox:
    """Reuse one original component map and a lazy EDT across marked triples."""

    def __init__(self, labels):
        if (not isinstance(labels, np.ndarray) or labels.ndim != 3
                or not labels.size or labels.dtype != np.uint8 or labels.max() > 2):
            raise ValueError("Expected nonempty 3-D uint8 labels in {0, 1, 2}")
        self.raw = ndi.label(labels == 1, _FULL)[0]
        self.boxes = ndi.find_objects(self.raw)
        self.elevation = None

    def select(self, k, p, x, mode):
        """Return a full-size boolean selection and a boolean acceptance flag."""
        if mode not in ("flat", "edt"):
            raise ValueError("Expected 'flat' or 'edt'")
        points = [_point(point, self.raw.shape) for point in (k, p, x)]
        owner = int(self.raw[points[0]])
        if not owner or len(set(points)) != 3 or any(
            self.raw[point] != owner for point in points[1:]
        ):
            raise ValueError("Mark three distinct voxels in one foreground component")

        box = self.boxes[owner - 1]
        keep, protect, exclude = (
            tuple(i - s.start for i, s in zip(point, box)) for point in points
        )
        # Calculate distances before cropping so that ROI edges and neighboring
        # foreground have the same treatment as in the full evaluation window.
        if mode == "edt" and self.elevation is None:
            distance = ndi.distance_transform_edt(self.raw > 0)
            np.negative(distance, out=distance)
            self.elevation = distance

        region = self.raw[box] == owner
        signal = self.elevation[box] if mode == "edt" else np.zeros(region.shape, np.uint8)
        markers = np.zeros(region.shape, np.int32)
        markers[keep], markers[protect], markers[exclude] = 1, 1, 2
        assigned = watershed(signal, markers, mask=region, connectivity=3)
        if assigned[keep] != 1 or assigned[protect] != 1 or assigned[exclude] != 2:
            raise RuntimeError("Watershed did not preserve all three markers")
        del region, markers

        # Test connectivity rather than assuming the two basins with ID 1 meet.
        # Reuse the watershed result as the component-label buffer.
        wanted = assigned == 1
        count = ndi.label(wanted, _FULL, output=assigned)
        if assigned[keep] != assigned[protect]:
            return self.raw == owner, False
        if count > 1:
            np.equal(assigned, assigned[keep], out=wanted)
        selected = np.zeros(self.raw.shape, bool)
        selected[box] = wanted
        return selected, True


def watershed_selection(labels, k, p, x, mode):
    """Select a connected 26-neighbor basin for three local ZYX marks.

    Use normalized uint8 labels (0 background, 1 foreground, 2 unknown).
    The wanted marks k and p and excluded mark x must be distinct points in
    the same original foreground component. Mode is 'flat' or 'edt' (negative
    Euclidean distance). Return (selection, True) for one connected basin
    containing k and p but not x. If the wanted marks disconnect, return
    (original_component, False). Invalid queries raise ValueError.
    """
    return WatershedBox(labels).select(k, p, x, mode)
