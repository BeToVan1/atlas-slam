"""Run against the Release version of the offline room mesh filter."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from room_scan import BIN
from surface_view import read_obj

SMOOTH = BIN / "atlas_smooth.exe"


@unittest.skipUnless(SMOOTH.exists(), "Build atlas_smooth in Release")
class SmoothTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "surface.obj"
        self.output = self.source.with_name("filtered.obj")

    def smooth(self):
        return subprocess.run([SMOOTH, self.source, self.output], capture_output=True, timeout=20)

    def test_smooths_a_bump_while_fixing_the_perimeter_and_hole(self):
        # Slight bump on a 1 cm grid. Leave a hole so both contours are tested.
        n = 13
        y, x = np.indices((n, n))
        z = np.full((n, n), -1.)
        z[8, 8] += .006
        vertices = np.column_stack([x.ravel()*.01, y.ravel()*.01, z.ravel()])
        faces = []
        for row in range(n-1):
            for col in range(n-1):
                if (row, col) == (3, 3):
                    continue
                i = row*n + col
                faces.extend([(i, i+1, i+n), (i+1, i+n+1, i+n)])
        with self.source.open("w", encoding="ascii") as file:
            for a, b, c in vertices:
                file.write(f"v {a} {b} {c}\n")
            for a, b, c in faces:
                file.write(f"f {a+1} {b+1} {c+1}\n")
        original = self.source.read_bytes()
        result = self.smooth()
        self.assertEqual(result.returncode, 0, result.stderr)
        xyz, normals, triangles = read_obj(self.output)
        # Open3D can renumber vertices in order of first use. Require a
        # one-to-one mapping that preserves all triangle corners.
        self.assertEqual(len(xyz), len(vertices))
        indices = np.full(len(vertices), -1)
        indices[np.asarray(faces)] = triangles
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(vertices)))
        np.testing.assert_array_equal(indices[faces], triangles)
        xyz = xyz[indices]
        boundary = (x == 0) | (y == 0) | (x == n-1) | (y == n-1)
        boundary[3:5, 3:5] = True
        fixed = boundary.ravel()
        np.testing.assert_allclose(xyz[fixed], vertices[fixed], atol=1e-6)
        self.assertLess(abs(xyz[8*n+8, 2]+1), .003)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-5)
        self.assertEqual(self.source.read_bytes(), original)

    def test_rejects_empty_surfaces_and_existing_output(self):
        self.source.write_text("v 0 0 1\n", encoding="ascii")
        self.assertNotEqual(self.smooth().returncode, 0)
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"keep")
        self.assertIn(b"new output path", self.smooth().stderr)
        self.assertEqual(self.output.read_bytes(), b"keep")
