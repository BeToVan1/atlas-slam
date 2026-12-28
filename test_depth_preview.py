"""Headless checks for the Windows OAK build, without a plugged-in device."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

EXE = Path(__file__).parent / "build/oak/Debug/atlas_depth.exe"


@unittest.skipUnless(EXE.exists(), "Build atlas_depth with ATLAS_WITH_DEPTHAI enabled")
class DepthPreviewTests(unittest.TestCase):
    def run_preview(self, source, output):
        return subprocess.run([EXE, source, "--snapshot", output], capture_output=True,
                              text=True, timeout=15, env=dict(os.environ, OPENCV_LOG_LEVEL="ERROR"))

    def test_simulated_depth_and_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "frame.png"
            result = self.run_preview("--sim", image)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("64x48 valid=100% center_m=3.75", result.stdout)
            self.assertTrue(image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            image.write_bytes(b"keep")
            self.assertNotEqual(self.run_preview("--sim", image).returncode, 0)
            self.assertEqual(image.read_bytes(), b"keep")

    def test_record_rejects_unsafe_targets_before_camera_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "existing.atlas"
            existing.write_bytes(b"keep")
            for target in (existing, Path(tmp) / "bad.txt"):
                result = subprocess.run([EXE, "--oak", "--record", target],
                                        capture_output=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Choose a new .atlas filename", result.stderr)
            self.assertEqual(existing.read_bytes(), b"keep")
            self.assertFalse((Path(tmp) / "bad.txt").exists())

    def test_record_requires_oak_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "new.atlas"
            result = subprocess.run([EXE, "--sim", "--record", target],
                                    capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Usage: atlas_depth", result.stderr)
            self.assertFalse(target.exists())

    def test_local_median_excludes_missing_depth_and_outliers(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "sample.atlas"
            header = b"ATLAS01\0F" + struct.pack("=Qii4d", 0, 7, 5, 40, 40, 3, 2)
            depths = [0.] * 35
            depths[0] = 9.0  # Outside the center patch, included in overall coverage.
            depths[15:20] = [1., 2., 0., 3., 60.]
            clip.write_bytes(header + struct.pack("=35d", *depths) + b"E")
            result = self.run_preview(clip, Path(tmp) / "partial.png")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("valid=14.2857% center_m=2.5", result.stdout)
            clip.write_bytes(header + bytes(35 * 8) + b"E")
            result = self.run_preview(clip, Path(tmp) / "missing.png")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("valid=0% center_m=0", result.stdout)
