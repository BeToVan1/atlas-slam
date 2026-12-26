import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from compare_filters import PAIR_MODES, compare
from record_filters import capture


class FilterCaptureTests(unittest.TestCase):
    @patch("record_filters.time.sleep")
    @patch("record_filters.subprocess.run")
    def test_controlled_capture(self, run, sleep):
        def fake_camera(command, stdout, check):
            self.assertTrue(check)
            self.assertEqual(command[3:8], ["--subpixel", "3", "--decimation", "1", "--filters"])
            command[2].write_bytes(b"ATLAS01\0" + b"".join(
                struct.pack("<cQii5d", b"F", i, 1, 1, 10, 10, 0, 0, 2)
                for i in range(30)) + b"E")
            stdout.write("Recording FPS=30.00")

        run.side_effect = fake_camera
        with tempfile.TemporaryDirectory() as base:
            folder = Path(base) / "run"
            capture(folder, "atlas.exe")
            modes = [call.args[0][-1] for call in run.call_args_list]
            self.assertEqual(modes, ["off", "median", "speckle", "median-speckle"])
            results = compare(folder, PAIR_MODES)
            for mode in modes:
                self.assertEqual(results[mode][2], {(0, 0, 40): 30})
                self.assertEqual((folder / f"controlled_{mode}.log").read_text(), "Recording FPS=30.00")
            with self.assertRaises(FileExistsError):
                capture(folder, "atlas.exe")
