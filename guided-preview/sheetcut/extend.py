"""Locate a core volume within a larger context in ZYX order."""


def bounds(shape, origin, size):
    """Return slices for a nonempty core fully contained in the context."""
    if not (len(shape) == len(origin) == len(size) == 3) or any(
            x < 0 or n < 1 or x + n > s for x, n, s in zip(origin, size, shape)):
        raise ValueError("Core outside supplied context")
    return tuple(slice(x, x + n) for x, n in zip(origin, size))

