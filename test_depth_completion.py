import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from depth_completion import complete_scan, fill_depth


class DepthCompletionTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((128, 160), 1500, dtype="<u2")
        self.photo = np.full((128, 160, 3), 100, dtype=np.uint8)

    def test_plane_preserves_every_observation(self):
        self.depth[40:70, 70:90] = 0
        self.depth[60, 75] = 250
        original = self.depth.copy()
        result = fill_depth(self.depth, self.photo)
        np.testing.assert_array_equal(self.depth, original)
        np.testing.assert_array_equal(result[original > 0], original[original > 0])
        self.assertEqual(result[55, 80], 1500)

    def test_conflicting_depths_and_unsupported_regions_stay_open(self):
        self.depth[:, 60:100] = 0
        self.depth[:, 100:] = 3000
        self.assertEqual(fill_depth(self.depth, self.photo)[64, 80], 0)
        self.depth[:, 20:] = 0
        self.assertEqual(fill_depth(self.depth, self.photo, "wide")[64, 125], 0)
        self.depth.fill(0)
        self.depth[32:36, 32:36] = 1500
        np.testing.assert_array_equal(fill_depth(self.depth, self.photo), self.depth)

    def test_wide_mode_reaches_farther_and_honors_a_color_edge(self):
        self.depth[:, 40:] = 0
        self.assertEqual(fill_depth(self.depth, self.photo)[64, 84], 0)
        self.assertEqual(fill_depth(self.depth, self.photo, "wide")[64, 84], 1500)
        self.depth[:, 100:] = 3000
        self.photo[:, :80] = 0
        self.photo[:, 80:] = 255
        result = fill_depth(self.depth, self.photo, "wide")
        self.assertLess(abs(int(result[64, 60]) - 1500), 25)
        self.assertLess(abs(int(result[64, 92]) - 3000), 25)
        self.depth[:, 100:] = 2500
        result = fill_depth(self.depth, self.photo, "wide")
        self.assertEqual(result[64, 80], 0)

    def test_requires_alignment_and_known_mode(self):
        with self.assertRaises(ValueError):
            fill_depth(self.depth, self.photo[1:])
        with self.assertRaises(ValueError):
            fill_depth(self.depth, self.photo, "anything")

    def test_completed_file_retains_metadata_and_source(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            scan, output = folder / "refined.room", folder / "estimated.room"
            self.depth[50:70, 60:90] = 0
            header = struct.pack("<4sii4d", b"ATR1", 160, 128, 100., 100., 80., 64.)
            data = header
            for i in range(2):
                pose = struct.pack("<Q12d", i+7, 1, 0, 0, i*.1, 0, 1, 0, 0, 0, 0, 1, 0)
                data += pose + self.depth.tobytes()
                self.assertTrue(cv2.imwrite(str(folder / f"color_{i}.png"), self.photo))
            scan.write_bytes(data)
            complete_scan(scan, folder, output, "careful")
            self.assertEqual(data, scan.read_bytes())
            result = output.read_bytes()
            self.assertEqual(result[:44], header)
            self.assertEqual(len(result), len(data))
            for offset in range(44, len(data), 104 + self.depth.nbytes):
                self.assertEqual(result[offset:offset+104], data[offset:offset+104])
                depths = np.frombuffer(result, "<u2", self.depth.size, offset+104)
                self.assertTrue(np.all(depths == 1500))
            with self.assertRaises(FileExistsError):
                complete_scan(scan, folder, output, "wide")
