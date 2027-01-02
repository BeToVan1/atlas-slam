import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from audit_depth import MODES, audit, compare, hide, patch_mask, score
from multi_scan import read_scan
from room_scan import BIN
from test_refine import record_cylinder


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        record_cylinder(self.root, 16)
        self.raw = self.root / "refined.room"
        (self.root / "depth.room").rename(self.raw)
        (self.root / "alignment.json").write_text(json.dumps({"scans": [{"start": 0}, {"start": 8}]}))

    def test_patches_are_disjoint_and_repeatable(self):
        a = patch_mask((200, 320), 1)
        np.testing.assert_array_equal(a, patch_mask((200, 320), 1))
        self.assertFalse(np.array_equal(a, patch_mask((200, 320), 2)))
        for side in (16, 40, 80):
            self.assertEqual(np.count_nonzero(a == side), side**2)

    def test_hidden_readings_are_excluded_until_scoring(self):
        masked = self.root / "copy.room"
        hide(self.raw, masked)
        raw = read_scan(self.raw)[0]
        altered = read_scan(masked)[0]
        np.testing.assert_array_equal(raw["pose"], altered["pose"])
        np.testing.assert_array_equal(raw["sequence"], altered["sequence"])
        for i, frame in enumerate(altered):
            expected = np.where(patch_mask((200, 320), i), 0, raw[i]["mm"])
            np.testing.assert_array_equal(frame["mm"], expected)
        del raw, altered
        empty = score(self.raw, masked)
        exact = score(self.raw, self.raw)
        for side in empty:
            self.assertIsNone(empty[side]["mae_mm"])
            self.assertEqual(empty[side]["filled"], 0)
            self.assertEqual(exact[side]["within_60mm"], side**2 * 16)
            self.assertEqual(exact[side]["mae_mm"], 0)

    def test_audit_uses_only_build_views(self):
        before = self.raw.read_bytes()
        for i in (0, 4, 8, 12):
            (self.root / f"color_{i}.png").unlink()
        work = self.root / "audit"
        work.mkdir()
        rows = audit(self.root, work, "extended")
        self.assertEqual(rows[80]["hidden"], 12*80*80)
        self.assertGreater(rows[16]["filled"], 0)
        self.assertEqual(before, self.raw.read_bytes())

    @unittest.skipUnless(shutil.which("node") and (BIN / "atlas_room.exe").exists(),
                         "Requires Node.js and the RGB-D build of atlas_room")
    def test_compare_keeps_textures_out_of_scoring_views(self):
        report = compare(self.root, self.root / "output")
        self.assertEqual(set(report["selection"]), set(MODES))
        self.assertEqual(set(report["check"]), {"wide", report["winner"]})
        self.assertEqual(report["texture_views"], report["groups"]["build"])
        self.assertTrue((self.root / "output" / "viewer.html").exists())
