import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from check_lighting import capture, center_metrics, compare


class LightingTests(unittest.TestCase):
    def test_sparse_and_changing_depth(self):
        # Only the center four pixels count. One is stable, one is sparse,
        # one alternates between surfaces, and one is outside the scan range.
        d = np.ones((4, 4, 4))
        d[:, 1, 1] = [1., 1.02, 0, 0]
        d[:, 1, 2] = [0, 0, 0, 1.]
        d[:, 2, 1] = [1., 2., 1., 2.]
        d[:, 2, 2] = [.1, 5., 0, 0]
        self.assertEqual(center_metrics(d), (7/16, .25))
        self.assertEqual(center_metrics(np.zeros_like(d)), (0., 0.))

    @patch("builtins.input", return_value="")
    @patch("check_lighting.time.sleep")
    @patch("check_lighting.subprocess.run")
    def test_fixed_capture_settings(self, run, sleep, prompt):
        def record(command, stdout, check):
            self.assertTrue(check)
            self.assertEqual(command[3:], ["--subpixel", "3", "--decimation", "1", "--filters", "off"])
            target = command[2]
            distance = 1. if target.stem == "brighter" else 0.
            target.write_bytes(b"ATLAS01\0" + b"".join(
                struct.pack("<cQii5d", b"F", i, 1, 1, 10, 10, 0, 0, distance)
                for i in range(30)) + b"E")

        run.side_effect = record
        with tempfile.TemporaryDirectory() as base:
            folder = Path(base) / "lighting"
            capture(folder, "atlas.exe")
            self.assertEqual(prompt.call_count, 2)
            self.assertEqual(compare(folder), [(0., 0.), (1., 1.)])
            with self.assertRaises(FileExistsError):
                capture(folder, "atlas.exe")
