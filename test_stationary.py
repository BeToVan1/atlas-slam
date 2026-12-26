import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compare_filters import measure
from stationary import fixed_map, read_clip


class StationaryTests(unittest.TestCase):
    def test_span_excludes_invalid_samples_and_sparse_pixels(self):
        depth = np.array([[1, 0, 1], [2, 0, 2], [3, 5, 0], [4, 1, 0]])[:, None, :]
        coverage, span = measure(depth)
        self.assertAlmostEqual(coverage, 7 / 12)
        np.testing.assert_allclose(span, [[2.4, np.nan, .8]])

    def test_count_frames_and_ignore_missing_depth(self):
        # Both pixels fall in the same voxel.
        frames = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])[:, None, :]
        maps = list(fixed_map(frames, (100, 100, 0, 0)))
        self.assertEqual([m[0, 0, 20] for m in maps], [1, 1, 2, 3])

    def test_height_and_depth_limits(self):
        frames = np.ones((1, 3, 3))
        frames[0, 1] = [0, 4, 4.1]
        cells = next(fixed_map(frames, (100, 10, 0, 1)))
        self.assertEqual(cells, {(0, 0, 80): 1, (0, -2, 20): 1})

    def test_clip_requires_clean_end(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.atlas"
            data = b"ATLAS01\0" + b"".join(
                struct.pack("<cQii5d", b"F", i, 1, 1, 10, 10, 0, 0, 2)
                for i in range(3))
            path.write_bytes(data + b"E")
            depth, k = read_clip(path)
            np.testing.assert_array_equal(depth, np.full((3, 1, 1), 2))
            self.assertEqual(k, [10, 10, 0, 0])
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                read_clip(path)
