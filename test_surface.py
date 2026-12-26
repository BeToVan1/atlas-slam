"""Exercise the actual C++ surface path with known depth steps and dropouts."""
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from surface_view import export, read_obj


EXE = Path(__file__).parent / "build/live/Release/atlas_surface.exe"


@unittest.skipUnless(EXE.exists(), "Build atlas_surface in the live Release build")
class SurfaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.clip = Path(temp.name) / "fixed.atlas"
        self.mesh = self.clip.with_suffix(".obj")

    def record(self, frames):
        with self.clip.open("wb") as f:
            f.write(b"ATLAS01\0")
            for i, z in enumerate(frames):
                f.write(struct.pack("<cQii4d", b"F", i, 64, 48, 100, 100, 32, 24))
                f.write(z.astype("<f8").tobytes())
            f.write(b"E")

    def reconstruct(self, crop=(0, 0, 64, 48), near=.5, far=2):
        return subprocess.run([EXE, self.clip, self.mesh, *map(str, crop), str(near), str(far)],
                              capture_output=True, text=True, timeout=20)

    def test_depth_edge_and_outlier(self):
        frames = np.ones((10, 48, 64))
        frames[:, :, 32:] = 1.5
        frames[0] = .6
        frames[1] = 0
        self.record(frames)
        result = self.reconstruct()
        self.assertEqual(result.returncode, 0, result.stderr)
        vertices, normals, triangles = read_obj(self.mesh)
        np.testing.assert_allclose(np.unique(vertices[:, 2]), [-1.5, -1], atol=1e-5)
        self.assertLess(np.ptp(vertices[triangles, 2], axis=1).max(), .001)
        self.assertGreater(normals[:, 2].mean(), .99)
        original = self.mesh.read_bytes()
        self.assertNotEqual(self.reconstruct().returncode, 0)
        self.assertEqual(original, self.mesh.read_bytes())
        html = self.mesh.with_suffix(".html")
        export(self.mesh, html)
        for key in ["@VERTICES@", "@TRIANGLES@", "@NORMALS@"]:
            self.assertNotIn(key, html.read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            export(self.mesh, html)

    def test_crop_keeps_camera_coordinates(self):
        self.record(np.ones((4, 48, 64)))
        result = self.reconstruct((36, 4, 60, 20))
        self.assertEqual(result.returncode, 0, result.stderr)
        p, _, _ = read_obj(self.mesh)
        np.testing.assert_allclose(p.mean(axis=0), [.155, .125, -1], atol=.002)

    def test_invalid_or_empty_input(self):
        self.record(np.zeros((8, 48, 64)))
        self.assertNotEqual(self.reconstruct().returncode, 0)
        self.assertNotEqual(self.reconstruct((0, 0, 65, 48)).returncode, 0)
        self.assertFalse(self.mesh.exists())
