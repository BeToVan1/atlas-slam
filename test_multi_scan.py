"""Automatic room registration, independent of any personal recordings."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from color_room import reconstruct
from multi_scan import Match, combine, place_scans, read_scan, register
from room_scan import BIN
from test_refine import record_cylinder


def offset(x, y, z):
    return np.array([[0, 0, 1, x], [0, 1, 0, y], [-1, 0, 0, z], [0, 0, 0, 1]], dtype=float)


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        points = rng.normal(size=(100, 3))
        self.expected = offset(.5, .1, -.3)
        targets = points @ self.expected[:3, :3].T + self.expected[:3, 3]
        views = np.arange(len(points))
        self.rows = np.column_stack((views % 2, views % 3, targets, points))

    def test_rigid_placement_with_false_matches(self):
        self.rows[:60, 2:5] = np.random.default_rng(7).normal(size=(60, 3))
        match = register(self.rows)
        self.assertEqual(match.inliers, 40)
        np.testing.assert_allclose(match.transform, self.expected, atol=1e-9)

    def test_rejects_single_view_and_line_of_features(self):
        self.assertIsNone(register(self.rows[:10]))
        one_view = self.rows.copy()
        one_view[:, 0] = 0
        self.assertIsNone(register(one_view))
        self.assertIsNone(register(np.tile(self.rows[:4], (20, 1))))
        self.rows[:, 2:8] = np.arange(len(self.rows))[:, None]
        self.assertIsNone(register(self.rows))

    def test_chain_uses_inverse_when_second_scan_is_placed_first(self):
        folders = [Path(name) for name in ("anchor", "detail", "middle")]
        a, b = offset(1, 0, 0), offset(0, 2, 3)
        matches = {(0, 2): Match(a, 90, .02, (3, 4)),
                   (1, 2): Match(b, 80, .03, (4, 5))}
        poses, parents = place_scans(folders, matches)
        self.assertEqual(parents, {0: None, 2: 0, 1: 2})
        np.testing.assert_allclose(poses[1] @ b, a)
        with self.assertRaisesRegex(ValueError, "detail"):
            place_scans(folders, {(0, 2): matches[0, 2]})

    def test_duplicate_folder_is_rejected_before_writing(self):
        with self.assertRaisesRegex(ValueError, "only once"):
            reconstruct(Path("."), Path("unused"), additional=[Path(".")])


class RoomTests(unittest.TestCase):
    def setUp(self):
        # Reuse the textured cylinder from the single-scan tests.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.a, self.b, self.output = root / "a", root / "b", root / "output"
        self.a.mkdir()
        self.scan = self.a / "depth.room"
        self.index = self.a / "frames.csv"
        record_cylinder(self.a, 5)
        shutil.copytree(self.a, self.b)
        self.second = self.b / "depth.room"

    def test_changed_lens_is_rejected(self):
        with self.second.open("r+b") as data:
            data.seek(12)
            data.write(np.float64(500).tobytes())
        with self.assertRaisesRegex(ValueError, "calibration"):
            combine([self.a, self.b], [self.scan, self.second], self.output)

    def test_no_shared_features_produces_no_merge(self):
        record_cylinder(self.b, 5, blank=True)
        with self.assertRaisesRegex(ValueError, "Insufficient overlap"):
            combine([self.a, self.b], [self.a / "depth.room", self.second], self.output)
        self.assertFalse((self.output / "refined.room").exists())

    @unittest.skipUnless(all((BIN / f"atlas_{name}.exe").exists() for name in ("refine", "room")),
                         "Build atlas_refine and atlas_room in Release")
    def test_reconstructs_two_different_origins_without_changing_inputs(self):
        # Give the second sweep a different coordinate system and fewer views.
        frames, _ = read_scan(self.second)
        cropped = frames[2:].copy()
        del frames
        for frame in cropped:
            frame["pose"] = (offset(.5, .2, -.3) @ np.vstack((frame["pose"], [0, 0, 0, 1])))[:3]
        self.second.write_bytes(self.scan.read_bytes()[:44] + cropped.tobytes())
        with (self.b / "frames.csv").open("w") as index:
            index.write(self.index.read_text().splitlines()[0] + "\n")
            for i in range(3):
                name = f"color_{i}.png"
                shutil.copyfile(self.a / f"color_{i+2}.png", self.b / name)
                index.write(f"{i},{i+2},{i*1000},{i*1000+1},{name}\n")
        originals = [s.read_bytes() for s in (self.scan, self.second)]
        viewer = reconstruct(self.a, self.output, additional=[self.b])
        self.assertIn('"starts":[0,5]', viewer.read_text(encoding="utf-8"))
        report = json.loads((self.output / "alignment.json").read_text())
        self.assertEqual(report["scans"][1]["parent"], 0)
        with (self.output / "frames.csv").open() as index:
            rows = list(csv.DictReader(index))
        self.assertEqual(rows[6]["color_us"], "1001")
        self.assertEqual(rows[6]["color_file"], "color_6.png")
        self.assertEqual((self.output / "color_6.png").read_bytes(), (self.a / "color_3.png").read_bytes())
        merged, _ = read_scan(self.output / "refined.room")
        np.testing.assert_allclose(merged["pose"][2:5], merged["pose"][5:], atol=.01)
        np.testing.assert_array_equal(merged["sequence"], np.arange(1, 9))
        np.testing.assert_array_equal(merged["mm"][5:], cropped["mm"])
        self.assertEqual(originals, [s.read_bytes() for s in (self.scan, self.second)])
