"""Checks for the fixed-pose reconstruction tuner. No camera required."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from multi_scan import read_scan
from room_scan import BIN
from test_refine import record_cylinder
from tune_room import (BASELINE, MODES, confirm_views, measure, partition,
                       smooth_depth, subset, summarize, tune)


class TunerTests(unittest.TestCase):
    def test_partition_is_disjoint_and_restarts_for_uneven_sweeps(self):
        groups = partition([0, 11], 21)
        self.assertEqual(groups["select"], [0, 8, 11, 19])
        self.assertEqual(groups["check"], [4, 15])
        self.assertEqual(sorted(sum(groups.values(), [])), list(range(21)))
        with self.assertRaises(ValueError):
            partition([0, 9], 13)

    def test_missing_pixels_do_not_get_depth_credit(self):
        photo = np.full((24, 32, 3), 100, np.uint8)
        mm = np.full((24, 32), 1000, np.uint16)
        mm[:, 24:] = 0
        inv = np.ones_like(mm, dtype=np.float32)
        exact = measure(photo, mm, photo, inv)
        self.assertAlmostEqual(summarize([exact])["score"], 100)
        inv[:, :8] = 0
        inv[:, 8:16] = .5
        image = photo.copy()
        image[:, :8] = 255
        partial = measure(photo, mm, image, inv)
        self.assertEqual(partial["coverage"], .75)
        self.assertEqual(partial["rgb_error"], 0)
        self.assertAlmostEqual(partial["depth"], 1/3)
        self.assertAlmostEqual(partial["depth_mae_mm"], 500)
        empty = measure(photo, mm, image, np.zeros_like(inv))
        self.assertEqual(summarize([empty])["score"], 0)

    def test_edge_score_penalizes_displaced_outline(self):
        photo = np.zeros((40, 40, 3), np.uint8)
        photo[:, 20:] = 255
        mm = np.full((40, 40), 1000, np.uint16)
        inv = np.ones(mm.shape)
        self.assertEqual(measure(photo, mm, photo, inv)["edge"], 1)
        self.assertEqual(measure(photo, mm, np.roll(photo, 7, axis=1), inv)["edge"], 0)


class RecordingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        record_cylinder(self.root, 16)
        self.scan = self.root / "refined.room"
        (self.root / "depth.room").rename(self.scan)
        (self.root / "alignment.json").write_text(json.dumps({"scans": [{"start": 0}]}))

    def test_subset_excludes_scoring_images_and_measured_depth(self):
        groups = partition([0, 8], 16)
        train = self.root / "train"
        for i in groups["select"] + groups["check"]:
            (self.root / f"color_{i}.png").unlink()
        self.assertEqual(subset(self.root, train, [0, 8], groups["build"]), [0, 6])
        data, _ = read_scan(train / "refined.room")
        raw, _ = read_scan(self.scan)
        np.testing.assert_array_equal(data, raw[groups["build"]])
        self.assertEqual(len(list(train.glob("color_*.png"))), 12)
        for j, i in enumerate(groups["build"]):
            self.assertEqual((train / f"color_{j}.png").read_bytes(),
                             (self.root / f"color_{i}.png").read_bytes())

    def test_median_keeps_holes_and_large_steps(self):
        frames, _ = read_scan(self.scan)
        data = frames.copy()
        del frames
        data["mm"][:] = 1000
        data["mm"][0, 60, 10:13] = [0, 1060, 1400]
        self.scan.write_bytes(self.scan.read_bytes()[:44] + data.tobytes())
        path = self.root / "median.room"
        smooth_depth(self.scan, path)
        out, _ = read_scan(path)
        self.assertEqual(out["mm"][0, 60, 10:13].tolist(), [0, 1000, 1400])
        np.testing.assert_array_equal(out["pose"], data["pose"])

    def test_no_support_across_sweep_boundary(self):
        path = self.root / "confirmed.room"
        confirm_views(self.scan, [0, 1], path)
        confirmed, _ = read_scan(path)
        self.assertFalse(confirmed["mm"][0].any())
        self.assertTrue(confirmed["mm"][2].any())

    @unittest.skipUnless(shutil.which("node") and (BIN / "atlas_room.exe").exists(),
                         "Requires Node.js and the RGB-D build of atlas_room")
    def test_end_to_end(self):
        output = self.root / "result"
        original = self.scan.read_bytes()
        report = tune(self.root, output)
        self.assertEqual(len(report["selection"]), 2 * len(MODES))
        self.assertEqual(set(report["check"]), {BASELINE, report["winner"]})
        for row in report["selection"].values():
            self.assertEqual(set(row["views"]), {0, 8})
        for row in report["check"].values():
            self.assertEqual(set(row["views"]), {4, 12})
        self.assertEqual(self.scan.read_bytes(), original)
        self.assertTrue((output / "viewer.html").is_file())
