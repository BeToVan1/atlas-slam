"""Checks with synthetic flat walls, openings, and disagreeing depth views."""
from pathlib import Path
import struct
import tempfile
import unittest

import cv2
import numpy as np

from multi_scan import read_scan
from plane_completion import apply_plane, complete_planes, fit_plane, regions


class PlaneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.raw = self.folder / "raw.room"
        self.output = self.folder / "estimated.room"
        self.lens = (100., 100., 64., 48.)
        self.wall = np.full((96, 128), 1000, dtype="<u2")
        y, x = np.indices(self.wall.shape)
        self.rays = np.stack(((x-64)/100, (48-y)/100, np.ones_like(x)), axis=-1)
        self.photo = np.zeros((*self.wall.shape, 3), np.uint8)

    def record(self, images):
        with self.raw.open("wb") as data:
            data.write(struct.pack("<4sii4d", b"ATR1", 128, 96, *self.lens))
            for i, mm in enumerate(images):
                pose = np.eye(4)[:3]
                pose[0, 3] = .05*i
                data.write(struct.pack("<Q12d", i+50, *pose.ravel()))
                data.write(mm.tobytes())
                self.assertTrue(cv2.imwrite(str(self.folder / f"color_{i}.png"), self.photo))

    def test_tilted_plane_with_outliers_and_degenerate_samples(self):
        rays = self.rays.reshape(-1, 3)
        normal = np.array([.1, -.2, .8])
        depths = 1 / (rays @ normal)
        depths[::4] = 3.
        np.testing.assert_allclose(fit_plane(rays, depths), normal, atol=1e-7)
        self.assertIsNone(fit_plane(rays[:100], depths[:100]))

    def test_photo_boundary_splits_two_panels(self):
        self.photo[:, 64:] = 220
        patches = list(regions(self.photo))
        self.assertEqual(len(patches), 2)
        self.assertFalse(any(mask[48, 10] and mask[48, 110] for mask in patches))

    def test_projection_protects_foreground_and_large_openings(self):
        mask = np.zeros_like(self.wall, bool)
        mask[10:86, 24:120] = True
        a = np.eye(4)[:3]
        b = a.copy()
        b[0, 3] = .1
        self.wall[48, 15] = self.wall[48, 113] = 0
        self.wall[48, 16] = 700
        self.wall[22:72, 42:90] = 2000
        result = self.wall.copy()
        apply_plane(mask, np.array([0., 0., 1.]), .9, self.rays, a, b, self.lens,
                    self.wall, result, np.zeros(self.wall.shape))
        self.assertEqual(result[48, 15], 1000)  # Mask moved left by ten pixels.
        self.assertEqual(result[48, 113], 0)
        self.assertEqual(result[48, 16], 700)
        self.assertEqual(result[48, 65], 2000)

    def test_stream_preserves_metadata_inputs_and_resets_between_scans(self):
        first = self.wall.copy()
        first[48, 60] = 2600  # Isolated outlier on a 1 m wall.
        self.record([first, self.wall, first, self.wall, self.wall, self.wall, first])
        original = self.raw.read_bytes()
        complete_planes(self.raw, self.folder, self.output, [0, 6])
        result, _ = read_scan(self.output)
        raw, _ = read_scan(self.raw)
        np.testing.assert_array_equal(result["sequence"], raw["sequence"])
        np.testing.assert_array_equal(result["pose"], raw["pose"])
        self.assertEqual(result[0]["mm"][48, 60], 1000)
        self.assertEqual(result[6]["mm"][48, 60], 2600)  # No second view in this scan.
        self.assertEqual(original, self.raw.read_bytes())
        with self.assertRaises(FileExistsError):
            complete_planes(self.raw, self.folder, self.output)

    def test_no_plane_from_contradictory_views(self):
        self.wall[40, 42] = 2100
        self.record([self.wall, np.full_like(self.wall, 3000)])
        complete_planes(self.raw, self.folder, self.output)
        self.assertEqual(self.output.read_bytes(), self.raw.read_bytes())

    def test_no_evidence_and_bad_boundaries(self):
        self.record([self.wall*0, self.wall*0])
        with self.assertRaisesRegex(ValueError, "boundaries"):
            complete_planes(self.raw, self.folder, self.output, [0, 0])
        complete_planes(self.raw, self.folder, self.output)
        self.assertEqual(self.output.read_bytes(), self.raw.read_bytes())
