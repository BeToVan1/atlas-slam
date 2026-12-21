"""Run after building atlas with the default Windows Debug configuration."""
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from live_view import scans, Viewer


class ViewerTests(unittest.TestCase):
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

    def test_missing_recording(self):
        with self.assertRaisesRegex(ValueError, "Cannot open recording"):
            list(scans("missing-recording.atlas"))
