"""Integration tests for the threaded map stream and local PLY snapshots."""
from collections import deque
from io import BytesIO
from pathlib import Path
import csv
import subprocess
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from map_layers import height_colors, load_snapshot, neighbor_counts, select_points
from live_view import DisplayFrame
from live_map import TrackingLog, TRACKER, read_diagnostics, save_snapshot, stream_map


class LiveMapTests(unittest.TestCase):
    def test_calibration_messages(self):
        messages, status = deque(), deque(maxlen=1)
        read_diagnostics(BytesIO(b"ATLAS_STATUS Hold still\nATLAS_STATUS Retrying (2/3)\n"
                                 b"Calibration failed\n"), messages, status)
        self.assertEqual(list(status), ["Retrying (2/3)"])
        self.assertEqual(list(messages), ["Calibration failed"])

    def test_live_subpixel(self):
        with self.assertRaises(ValueError):
            stream_map("saved.atlas", Event(), deque(), subpixel="3")
        for mode in ("off", "3"):
            with patch("live_map.subprocess.Popen", side_effect=OSError("mock camera")) as launch:
                with self.assertRaisesRegex(OSError, "mock camera"):
                    stream_map(None, Event(), deque(), subpixel=mode)
                self.assertEqual(launch.call_args.args[0][-2:], ["--subpixel", mode])

    def test_recent_confirmations(self):
        with patch("live_map.subprocess.Popen", side_effect=OSError("mock camera")) as launch:
            with self.assertRaisesRegex(OSError, "mock camera"):
                stream_map(None, Event(), deque(), min_frames=3, confirm_window=5)
            self.assertEqual(launch.call_args.args[0][-4:], ["--confirm-window", "5", "--min-frames", "3"])

    def test_tracking_resolution(self):
        with patch("live_map.subprocess.Popen", side_effect=OSError("mock camera")) as launch:
            with self.assertRaisesRegex(OSError, "mock camera"):
                stream_map(None, Event(), deque(), icp_cm=6)
            self.assertEqual(launch.call_args.args[0][-2:], ["--icp-voxel", "0.06"])

    def test_history_stops_at_displayed_frame_and_continues(self):
        history = TrackingLog()
        self.addCleanup(history.buffer.close)
        pose = np.eye(3, 4)
        cloud = np.zeros((3, 3))
        for index, status in enumerate(("Tracking", "Lost", "Recovered")):
            history.record(DisplayFrame(10 + index, pose, cloud, status), index / 10, 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.csv"
            history.save(path, 11)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["frame"] for r in rows], ["10", "11"])
            self.assertEqual(rows[-1]["status"], "Lost")
            self.assertEqual(rows[-1]["accepted"], "0")
            with self.assertRaises(FileExistsError):
                history.save(path, 12)
            pose[0, 3] = .12
            history.record(DisplayFrame(14, pose, cloud, "Tracking"), .4, 3)
            second = path.with_name("next.csv")
            history.save(second, 14)
            with second.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["accepted"] for r in rows], ["1", "0", "1", "1"])
            self.assertEqual(float(rows[0]["x_m"]), 0)
            self.assertEqual(float(rows[-1]["x_m"]), .12)

    def test_layers(self):
        # Neighbors above and below the displayed layer still count.
        cloud = np.array([[.01, .01, 0], [.01, -.01, 0], [.01, .06, 0], [2, .01, 0]])
        original = cloud.copy()
        counts = neighbor_counts(cloud)
        np.testing.assert_array_equal(counts, [2, 1, 1, 0])
        np.testing.assert_array_equal(select_points(cloud, counts, 2, .025, .05), cloud[:1])
        np.testing.assert_array_equal(select_points(cloud, counts, 0, 0, None), original)
        np.testing.assert_array_equal(cloud, original)
        self.assertEqual(len(set(height_colors(np.array([-1., 0., 1.])))), 3)
        self.assertFalse(len(neighbor_counts(np.empty((0, 3)))))

    def test_distinct_neighbors(self):
        block = (np.indices((3, 3, 3)).reshape(3, -1).T - 1) * .05 + .01
        for far in (1., 500.):
            points = np.vstack([block, block[0], [far, far, far]])
            support = neighbor_counts(points)
            self.assertEqual(support[13], 26)
            self.assertEqual(support[0], 7)
            self.assertEqual(support[-1], 0)

    def test_snapshot(self):
        points = np.array([[1., -2., 3.], [0., 1., 2.]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.ply"
            save_snapshot(points, path)
            np.testing.assert_array_equal(load_snapshot(path), points)
            header, xyz = path.read_bytes().split(b"end_header\n")
            self.assertIn(b"element vertex 2", header)
            np.testing.assert_array_equal(np.frombuffer(xyz, "<f8").reshape(-1, 3), points)
            with self.assertRaises(FileExistsError):
                save_snapshot(points, path)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                load_snapshot(path)

    @unittest.skipUnless(TRACKER.exists(), "Build the combined live target first")
    def test_map_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sim.atlas"
            subprocess.run([TRACKER.with_name("atlas.exe"), "--record", path], check=True,
                           stdout=subprocess.PIPE, timeout=20)
            updates = deque()
            history = TrackingLog()
            self.addCleanup(history.buffer.close)
            stream_map(path, Event(), updates, history=history)
            history.save(path.with_suffix(".csv"), updates[-1][0].sequence)
            with path.with_suffix(".csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 36)
            self.assertEqual(int(rows[-1]["voxels"]), len(updates[-1][0].cloud))
            self.assertEqual([frame.sequence for frame, _ in updates], list(range(36)))
            self.assertGreater(len(updates[-1][0].cloud), len(updates[0][0].cloud))
            self.assertGreater(updates[-1][1], 0)
            confirmed = deque()
            stream_map(path, Event(), confirmed, min_frames=3)
            self.assertEqual(len(confirmed), len(updates))
            self.assertEqual(len(confirmed[0][0].cloud) + len(confirmed[1][0].cloud), 0)
            self.assertGreater(len(confirmed[-1][0].cloud), 0)
            self.assertLess(len(confirmed[-1][0].cloud), len(updates[-1][0].cloud))
            clipped = deque()
            stream_map(path, Event(), clipped, max_depth=0.001)
            self.assertEqual(len(clipped), len(updates))
            for (full, _), (empty, _) in zip(updates, clipped):
                self.assertEqual(len(empty.cloud), 0)
                self.assertEqual(full.status, empty.status)
                np.testing.assert_allclose(full.pose, empty.pose, atol=1e-6)
            stop = Event()
            stop.set()
            stream_map(path, stop, deque())

    @unittest.skipUnless(TRACKER.exists(), "Build the combined live target first")
    def test_missing_file(self):
        with self.assertRaisesRegex(RuntimeError, "Cannot open recording"):
            stream_map("missing-live-recording.atlas", Event(), deque())
