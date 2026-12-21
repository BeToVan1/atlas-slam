"""Tracking tests use the Debug simulator, with no external dataset required."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from live_view import scans
from tracking import mapped_frames


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.walk = [scan for _, scan in scans()]

    def test_rejected_frames_never_move_reference_or_add_points(self):
        a, b, c = self.walk[:3]
        blank = np.zeros_like(a)
        frames = list(mapped_frames(enumerate([a, b, blank, blank, b, c])))
        for i, state in [(2, "Uncertain"), (3, "Lost")]:
            self.assertTrue(frames[i].status.startswith(state))
            self.assertEqual(len(frames[i].cloud), 0)
            np.testing.assert_array_equal(frames[i].pose, frames[1].pose)
        self.assertEqual(frames[4].status, "Recovered")
        # ICP matches the scan against a subset of valid surface normals.
        # Require the revisited pose to agree within 5 mm and 0.1 degrees.
        drift = frames[4].pose - frames[1].pose
        self.assertLess(np.linalg.norm(drift[:2]), .005)
        self.assertLess(abs(np.degrees(drift[2])), .1)
        self.assertEqual(frames[5].status, "Tracking")

    def test_long_gap_does_not_relock_on_symmetric_room(self):
        walk = self.walk.copy()
        walk[8:10] = [np.full_like(walk[0], np.nan)] * 2
        frames = list(mapped_frames(enumerate(walk)))
        self.assertTrue(all(not len(f.cloud) for f in frames[8:]))
        self.assertIn("restart required", frames[25].status)

    def test_flat_start_and_partial_depth(self):
        v, u = np.indices((48, 64))
        wall = np.stack((u/40, v/40, np.ones_like(u)), axis=-1).reshape(-1, 3)
        view = self.walk[0].copy()
        view[:100] = np.nan
        first, second = mapped_frames(enumerate([wall, view]))
        self.assertFalse(len(first.cloud))
        self.assertEqual(len(second.cloud), 2972)
        self.assertTrue(np.isfinite(second.cloud).all())

    def test_zero_depth_recording_reaches_tracker(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "covered.atlas"
            file.write_bytes(b"ATLAS01\0F" + struct.pack("=Qii4d", 7, 64, 48, 40, 40, 32, 24)
                             + bytes(3072*8) + b"E")
            frame, = mapped_frames(scans(file))
            self.assertEqual(frame.sequence, 7)
            self.assertFalse(len(frame.cloud))
