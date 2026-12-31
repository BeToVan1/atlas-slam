import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flat_patch import fit_patch, patch_scan


class FlatPatchTests(unittest.TestCase):
    lens = (100., 100., 40., 32.)
    corners = [20, 10, 60, 10, 60, 52, 20, 52]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "raw.room"
        self.dest = self.source.with_name("patched.room")
        self.mm = np.full((64, 80), 1000, dtype="<u2")

    def write(self, path, first, second, shift=.1):
        with path.open("wb") as stream:
            stream.write(struct.pack("<4sii4d", b"ATR1", 80, 64, *self.lens))
            for i, frame in enumerate([first, second]):
                stream.write(struct.pack("<Q12d", i+5, 1,0,0,i*shift, 0,1,0,0, 0,0,1,0))
                stream.write(frame.tobytes())

    def test_projection_repair_and_occlusion(self):
        second = self.mm.copy()
        self.mm[32, 40] = 0
        self.mm[32, 41] = 1800
        second[32, 30] = 0  # Camera moved right 10 cm, so x shifts left 10 pixels.
        second[32, 31] = 700
        second[32, 58] = 0  # Outside the projected patch.
        self.write(self.source, self.mm, second)
        original = self.source.read_bytes()
        views = patch_scan(self.source, self.source, self.dest, 1, self.corners)
        self.assertEqual(views, [1, 2])
        self.assertEqual(self.source.read_bytes(), original)
        result = self.dest.read_bytes()
        self.mm[32, 40:42] = 1000
        second[32, 30] = 1000
        self.write(self.source, self.mm, second)
        self.assertEqual(result, self.source.read_bytes())
        with self.assertRaises(FileExistsError):
            patch_scan(self.source, self.source, self.dest, 1, self.corners)

    def test_estimates_cannot_confirm_a_plane(self):
        completed = self.source.with_name("filled.room")
        self.write(completed, self.mm, self.mm)
        for z in (0, 2200):
            self.write(self.source, self.mm, np.full_like(self.mm, z))
            with self.assertRaisesRegex(ValueError, "second view"):
                patch_scan(self.source, completed, self.dest, 1, self.corners)
            self.assertFalse(self.dest.exists())
        self.write(completed, self.mm, self.mm, shift=.2)
        with self.assertRaisesRegex(ValueError, "metadata"):
            patch_scan(self.source, completed, self.dest, 1, self.corners)
        self.assertFalse(self.dest.exists())

    def test_refuse_bad_markings_and_insufficient_support(self):
        for corners in ([-1, 10] + self.corners[2:], [0, 0]*4):
            with self.assertRaises(ValueError):
                fit_patch(self.mm, corners, self.lens)
        self.mm[:, 24:] = 0
        with self.assertRaisesRegex(ValueError, "Too few"):
            fit_patch(self.mm, self.corners, self.lens)

    def test_tilted_plane_with_outliers(self):
        y, x = np.indices(self.mm.shape)
        self.mm[:] = np.rint(1000 / (1 + .003*(x-40) - .002*(y-32)))
        self.mm[::5] = 2200
        xyz = fit_patch(self.mm, self.corners, self.lens)
        np.testing.assert_allclose(xyz @ [.3, .2, 1.], 1, atol=.002)
