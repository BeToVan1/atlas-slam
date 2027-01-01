"""Synthetic checks for joint alignment of overlapping sweeps."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from multi_scan import read_scan
from refine_alignment import refine_poses, save_poses
from test_refine import record_cylinder


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20)
        self.poses = np.repeat(np.eye(4)[None, :3], 6, axis=0)
        self.poses[3:, 0, 3] = .08
        xyz = rng.normal(size=(150, 3))
        # No feature observations for views 1 and 4.
        indices = np.arange(len(xyz)) % 2 * 2
        self.rows = np.column_stack((indices, indices+3, xyz, xyz+[.08, 0, 0]))

    def test_corrects_offset_and_interpolates_missing_view(self):
        original = self.poses.copy()
        self.rows[:25, 5:] += 10
        fixed, stats = refine_poses(self.poses, [0, 3], self.rows)
        np.testing.assert_array_equal(self.poses, original)
        np.testing.assert_array_equal(fixed[0], original[0])
        np.testing.assert_allclose(fixed[3:, 0, 3], 0, atol=.005)
        np.testing.assert_allclose(np.linalg.det(fixed[:, :, :3]), 1, atol=1e-8)
        self.assertEqual(stats["matches"], 125)
        self.assertLess(stats["after_m"], .002)

    def test_declines_too_few_or_already_aligned_matches(self):
        with self.assertRaisesRegex(ValueError, "Not enough"):
            refine_poses(self.poses, [0, 3], self.rows[:10])
        self.rows[:, 5:] = self.rows[:, 2:5]
        self.poses[3:, 0, 3] = 0
        with self.assertRaisesRegex(ValueError, "No improvement"):
            refine_poses(self.poses, [0, 3], self.rows)

    def test_only_poses_change(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp)
            record_cylinder(src, 6)
            scan = src / "refined.room"
            (src / "depth.room").rename(scan)
            (src / "alignment.json").write_text('{"scans":[{"start":0},{"start":3}]}')
            before = scan.read_bytes()
            frames, _ = read_scan(scan)
            dest = src / "aligned"
            save_poses(src, dest, frames, self.poses, {"matches": 100})
            saved, _ = read_scan(dest / "refined.room")
            np.testing.assert_array_equal(saved["pose"], self.poses)
            for field in ("mm", "sequence"):
                np.testing.assert_array_equal(saved[field], frames[field])
            self.assertEqual(before, scan.read_bytes())
            for name in ["frames.csv", "color_5.png"]:
                self.assertEqual((src / name).read_bytes(), (dest / name).read_bytes())
            report = json.loads((dest / "alignment.json").read_text())
            self.assertEqual(report["pose_refinement"]["matches"], 100)
            del saved, frames
