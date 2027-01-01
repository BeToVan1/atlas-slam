"""Cross-sweep depth checks with synthetic poses, occlusions and missing pixels."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from depth_consistency import RULES, adjust, compare_sweeps, project_depth, rays, votes
from multi_scan import read_scan
from room_scan import BIN
from test_refine import record_cylinder
from tune_room import tune


class VoteTests(unittest.TestCase):
    def setUp(self):
        self.lens = (100., 100., 16., 16.)
        self.xy = rays((32, 32), self.lens)
        self.frames = np.zeros(7, dtype=[("pose", float, (3, 4)), ("mm", "<u2", (32, 32))])
        self.frames["pose"] = np.eye(4)[:3]
        self.frames["mm"] = 2000

    def compare(self):
        mm = self.frames[0]["mm"]
        change, support, conflicts = votes(self.frames[0], self.frames, [0, 2, 5], 0,
                                           self.xy, self.lens)
        return {name: adjust(mm, change, support, conflicts, name) for name in RULES}

    def test_translated_camera_needs_different_pixel_and_forward_depth(self):
        self.frames[2]["pose"][:, 3] = [.15, -.15, .5]
        u, v, z, _ = project_depth(*self.xy, self.frames[0]["mm"], self.frames[0]["pose"],
                                   self.frames[2]["pose"], self.lens)
        np.testing.assert_allclose([u[16, 16], v[16, 16], z[16, 16]], [6, 6, 1500])
        self.frames["mm"][2:] = 0
        self.frames[2]["mm"][6, 6] = 1540
        self.assertEqual(self.compare()["blend"][16, 16], 2020)

    def test_each_sweep_votes_once_and_reference_sweep_is_excluded(self):
        self.frames["mm"][1] = 1990
        self.frames["mm"][2:5] = 2060
        self.frames["mm"][5:] = 1970
        self.frames["mm"][0, 2, 3] = 0
        out = self.compare()
        self.assertEqual(out["blend"][16, 16], 2010)
        self.assertEqual(out["blend"][2, 3], 0)
        self.assertEqual(out["veto"][16, 16], 2000)

    def test_occlusions_holes_and_single_observations_cannot_veto(self):
        self.frames["mm"][2:5] = 1200
        self.frames["mm"][5] = 0
        self.frames["mm"][6] = 3000
        for mm in self.compare().values():
            self.assertTrue(np.all(mm == 2000))

    def test_removal_requires_independent_contradictions_and_no_agreement(self):
        self.frames["mm"][2:5] = 2500
        self.frames["mm"][5:] = 0
        out = self.compare()
        self.assertEqual(out["strict"][16, 16], 0)
        self.assertEqual(out["combined"][16, 16], 2000)
        self.frames["mm"][5:] = 2600
        self.assertEqual(self.compare()["combined"][16, 16], 0)
        self.frames["mm"][4] = 2000
        self.assertEqual(self.compare()["strict"][16, 16], 2000)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        record_cylinder(self.root, 16)
        self.scan = self.root / "refined.room"
        (self.root / "depth.room").rename(self.scan)
        (self.root / "alignment.json").write_text(json.dumps({"scans": [{"start": 0}, {"start": 8}]}))

    def test_rejects_unrelated_poses_and_single_sweep(self):
        out = {"blend": self.root / "out.room"}
        with self.assertRaisesRegex(ValueError, "two separate"):
            compare_sweeps(self.scan, self.scan, [0], out)
        frames, _ = read_scan(self.scan)
        changed = frames.copy()
        del frames
        changed[1]["pose"][0, 3] += .5
        other = self.root / "shifted.room"
        other.write_bytes(self.scan.read_bytes()[:44] + changed.tobytes())
        with self.assertRaisesRegex(ValueError, "same cameras"):
            compare_sweeps(self.scan, other, [0, 8], out)
        self.assertFalse(out["blend"].exists())

    @unittest.skipUnless(shutil.which("node") and (BIN / "atlas_room.exe").exists(),
                         "Requires Node.js and the RGB-D build of atlas_room")
    def test_cross_scan_tuning(self):
        before = self.scan.read_bytes()
        output = self.root / "out"
        report = tune(self.root, output, cross_scan=True)
        self.assertEqual(set(report["selection"]), {name+"_photos" for name in ["median", *RULES]})
        self.assertEqual(set(report["check"]), {"median_photos", report["winner"]})
        self.assertEqual(report["groups"]["check"], [4, 12])
        votes = report["build_votes"].copy()
        valid = votes.pop("valid")
        self.assertEqual(sum(votes.values()), valid)
        self.assertLessEqual(valid, 12*320*200)
        self.assertTrue((output / "viewer.html").is_file())
        self.assertEqual(before, self.scan.read_bytes())
