"""Display tools for ATLAS maps. Coordinates are in meters relative to the first pose."""
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate1d
from scipy.spatial import cKDTree


def load_snapshot(path):
    """Read the XYZ-only binary PLY written by the live viewer."""
    with Path(path).open("rb") as stream:
        def line():
            return stream.readline(256).rstrip(b"\r\n")

        if line() != b"ply" or line() != b"format binary_little_endian 1.0":
            raise ValueError("Expected a binary ATLAS map saved with Save PLY.")
        vertex = line().split()
        if len(vertex) != 3 or vertex[:2] != [b"element", b"vertex"]:
            raise ValueError("Missing PLY vertex count.")
        count = int(vertex[2])
        if not 0 < count <= 16 * 1024 * 1024:
            raise ValueError("Invalid PLY vertex count.")
        for axis in (b"x", b"y", b"z"):
            if line() != b"property double " + axis:
                raise ValueError("Expected ATLAS XYZ coordinates.")
        if line() != b"end_header" or Path(path).stat().st_size - stream.tell() != count * 24:
            raise ValueError("Unexpected PLY layout or file size.")
        cloud = np.fromfile(stream, dtype="<f8", count=count * 3).reshape(count, 3)
    if not np.isfinite(cloud).all() or np.abs(cloud).max() > 1e5:
        raise ValueError("Invalid map coordinates.")
    return cloud


def neighbor_counts(cloud):
    """Count distinct occupied neighbors of each 5 cm voxel, excluding itself."""
    if not len(cloud):
        return np.empty(0, dtype=np.uint8)
    cells = np.floor(cloud / .05).astype(np.int64)
    cells -= cells.min(axis=0)
    shape = tuple(int(v) + 1 for v in cells.max(axis=0))
    if shape[0] * shape[1] * shape[2] > 8_000_000:
        # A large empty span must not allocate a room-sized dense array.
        unique, inverse = np.unique(cells, axis=0, return_inverse=True)
        counts = cKDTree(unique).query_ball_point(unique, 1, p=np.inf, return_length=True)
        return (counts[inverse.ravel()] - 1).astype(np.uint8)
    grid = np.zeros(shape, dtype=np.uint8)
    grid[tuple(cells.T)] = 1
    for axis in range(3):
        grid = correlate1d(grid, [1, 1, 1], axis=axis, mode="constant")
    return grid[tuple(cells.T)] - 1


def select_points(cloud, neighbors, minimum, center, thickness):
    """Apply the height slice after checking support in the whole cloud."""
    if minimum == 0 and thickness is None:
        return cloud
    keep = neighbors >= minimum if minimum else np.ones(len(cloud), dtype=bool)
    if thickness is not None:
        keep &= (cloud[:, 1] >= center - thickness / 2) & (cloud[:, 1] < center + thickness / 2)
    return cloud[keep]


# Fixed range so a given height retains its color as new scans arrive.
def height_colors(y):
    stops = np.array([[87, 121, 236], [36, 188, 231], [70, 232, 196],
                      [242, 215, 108], [255, 118, 92]])
    channels = [np.interp(y, [-1.5, -.75, 0, .75, 1.5], channel).astype(np.uint32)
                for channel in stops.T]
    return 0xff000000 | (channels[0] << 16) | (channels[1] << 8) | channels[2]
