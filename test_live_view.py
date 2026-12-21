"""Run after building atlas with the default Windows Debug configuration."""
from io import BytesIO
import struct
import subprocess
import tempfile
import unittest
from threading import Event
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication
from live_view import HEADER, TRACKER, read_frames, read_points, scans, spatial_frames, Viewer


class ViewerTests(unittest.TestCase):
    def test_incomplete_viewer_packets(self):
        header = HEADER.pack(b"ATV2", 4, 3, 0)
        for packet in (header[:-1], header + bytes(12*8), b"BAD!" + header[4:],
                       HEADER.pack(b"ATV2", 4, 3, 3), HEADER.pack(b"ATV2", 4, 0, 0)):
            with self.assertRaises(ValueError):
                list(read_frames(BytesIO(packet)))

    @unittest.skipUnless(TRACKER.exists(), "Build atlas_track in Release first")
    def test_voxel_export_keeps_one_snapshot(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "room.ply"
            view = Viewer(export=path, voxel=0.2)
            try:
                view.pause()
                for _ in range(37):
                    view.pending.result(timeout=5)
                    view.advance()
                self.assertTrue(view.done)
                self.assertFalse(view.slider.isEnabled())
                frames = view.scene.frames
                self.assertEqual(len(frames), 36)
                for old in frames[:-1]:
                    self.assertEqual(len(old.cloud), 0)
                    self.assertTrue(old.pose.flags.owndata)
                lines = path.read_text().splitlines()
                self.assertIn(f"element vertex {len(frames[-1].cloud)}", lines)
                xyz = np.loadtxt(lines[lines.index("end_header")+1:])
                np.testing.assert_array_equal(xyz, frames[-1].cloud)
            finally:
                view.close()

    @unittest.skipUnless(TRACKER.exists(), "Build atlas_track in Release first")
    def test_cpp_world_points(self):
        frames = list(spatial_frames())
        self.assertEqual(len(frames), 36)
        self.assertEqual(frames[18].status, "Motion assisted")
        np.testing.assert_allclose(frames[0].pose, np.eye(4)[:3])
        for f, (seq, local) in zip(frames, scans()):
            self.assertEqual(f.sequence, seq)
            expected = local @ f.pose[:, :3].T + f.pose[:, 3]
            np.testing.assert_allclose(f.cloud, expected, atol=1e-10)

    @unittest.skipUnless(TRACKER.exists(), "Build atlas_track in Release first")
    def test_tracker_failure_keeps_last_valid_map(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lost.atlas"
            subprocess.run(["build/Debug/atlas.exe", "--record", path], check=True)
            data = path.read_bytes()
            start = 8 + 1 + struct.calcsize("=Qii4d") + 3072*8
            blank = b"F" + struct.pack("=Qii4d", 1, 64, 48, 40, 40, 32, 24) + bytes(3072*8)
            repeat = b"F" + struct.pack("=Q", 3) + data[17:start]
            second = b"F" + struct.pack("=Q", 2) + blank[9:]
            path.write_bytes(data[:start] + blank + second + repeat + b"E")
            app = QApplication.instance() or QApplication([])
            view = Viewer(path)
            try:
                view.pause()
                for expected in ("Tracking", "Uncertain", "Lost", "Recovered"):
                    view.pending.result(timeout=5)
                    view.advance()
                    self.assertIn(expected, view.stats.text())
                frames = view.scene.frames
                self.assertEqual([len(f.cloud) for f in frames], [3072, 0, 0, 3072])
                self.assertTrue(view.play.isEnabled())
                view.select(2)
                self.assertIn("pose held", view.stats.text())
                self.assertIn("3,072 points", view.stats.text())
                view.select(3)
                self.assertIn("6,144 points", view.stats.text())
            finally:
                view.close()

    def test_truncated_binary_scan(self):
        with self.assertRaisesRegex(ValueError, "Incomplete point cloud"):
            list(read_points(BytesIO(bytes(8 + 3072 * 24 - 1))))

    def test_binary_matches_text(self):
        text = subprocess.check_output(["build/Debug/atlas.exe", "--points"])
        lines = text.splitlines()
        packets = list(scans())
        self.assertEqual(len(lines), len(packets))
        for line, (seq, points) in zip(lines, packets):
            number, data = line.split(b" ", 1)
            self.assertEqual(int(number), seq)
            np.testing.assert_array_equal(points.ravel(), np.fromstring(data, sep=" "))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "walk.atlas"
            subprocess.run(["build/Debug/atlas.exe", "--record", path], check=True)
            reference = list(scans())
            replay = list(scans(path))
            self.assertEqual(len(reference), 36)
            self.assertEqual(len(replay), 36)
            for (seq, xyz), (other_seq, other_xyz) in zip(reference, replay):
                self.assertEqual(seq, other_seq)
                np.testing.assert_array_equal(xyz, other_xyz)
            np.testing.assert_allclose(reference[0][1][24*64+32], [0, 0, 3.75])

            app = QApplication.instance() or QApplication([])
            view = Viewer(path)
            view.setAttribute(Qt.WA_DontShowOnScreen)
            view.show()
            try:
                view.pause()
                for _ in range(37):
                    view.pending.result(timeout=10)
                    view.advance()
                self.assertTrue(view.done)
                self.assertEqual(len(view.scene.frames), 36)
                self.assertIn("110,592", view.stats.text())
                view.toggle_play()
                self.assertEqual(view.scene.index, 0)
                view.pause()
                view.slider.setValue(12)
                view.toggle_scan(True)
                self.assertIn("3,072", view.stats.text())
                view.scene.reset(True)
                app.processEvents()
                self.assertFalse(view.grab().isNull())
            finally:
                view.close()

    def test_busy_tracker_leaves_qt_responsive(self):
        started, release, closed = Event(), Event(), Event()

        def slow_source():
            try:
                started.set()
                release.wait(5)
                yield 0, np.zeros((3072, 3))
            finally:
                closed.set()

        app = QApplication.instance() or QApplication([])
        with patch("live_view.scans", return_value=slow_source()):
            view = Viewer(planar=True)
        try:
            self.assertTrue(started.wait(2))
            view.advance()
            QTimer.singleShot(0, view.pause)
            app.processEvents()
            self.assertFalse(view.timer.isActive())
            self.assertFalse(view.pending.done())
            self.assertFalse(view.scene.frames)
        finally:
            view.close()
            release.set()
        self.assertTrue(closed.wait(2))

    def test_missing_recording(self):
        with self.assertRaisesRegex(ValueError, "Cannot open recording"):
            list(scans("missing-recording.atlas"))
