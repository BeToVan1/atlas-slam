"""Exercise the same depth measurement path without a connected OAK."""
import csv
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

CHECK = Path(__file__).resolve().parent / "build/oak/Release/atlas_depth_check.exe"


def recording(path, depth, missing=0):
    with path.open("wb") as out:
        out.write(b"ATLAS01\0")
        for i in range(30):
            out.write(b"F" + struct.pack("<Qii4d", i, 64, 48, 40, 40, 32, 24))
            # Background, small holes and occasional outliers should not dominate.
            pixels = [9.] * (64 * 48)
            for y in range(9, 40):
                for x in range(17, 48):
                    pixels[y * 64 + x] = 0 if i < missing or x < 20 else (4. if i == 15 else depth)
            out.write(struct.pack("<3072d", *pixels))
        out.write(b"E")


@unittest.skipUnless(CHECK.exists(), "Build the OAK depth check first")
class DepthCheckTest(unittest.TestCase):
    def test_paired_depth_and_missing_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.atlas" for i in range(4)]
            for path, z in zip(paths, [1., 1.02, 1.28, 1.2994]):
                recording(path, z, 6)
            cmd = [CHECK, "--replay", *paths]
            result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, check=True)
            self.assertIn("off=28.00  3-bit=27.94", result.stdout)
            with next((Path(folder) / "recordings").glob("replay_*.csv")).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 120)
            self.assertEqual(rows[0]["median_m"], "")
            self.assertEqual(rows[-1]["position"], "far")
            recording(paths[0], 1., 7)
            result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Low center coverage", result.stderr)
