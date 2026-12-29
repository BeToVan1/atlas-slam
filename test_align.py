"""Check the offline Open3D scan alignment tool using known room coordinates."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from room_scan import BIN

ALIGN = BIN / "atlas_align.exe"


@unittest.skipUnless(ALIGN.exists(), "Build atlas_align in Release")
class AlignmentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.reference = Path(folder.name) / "reference.obj"
        self.moving = Path(folder.name) / "moving.obj"

    @staticmethod
    def save(path, points):
        with path.open("w", encoding="ascii") as out:
            for x, y, z in points:
                out.write(f"v {x} {y} {-z}\n")  # ATLAS to OBJ
            out.write("f 1 2 3\nf 1 3 4\nf 1 4 2\nf 2 4 3\n")

    def align(self, *args):
        return subprocess.run([ALIGN, self.reference, self.moving, *args],
                              capture_output=True, text=True, timeout=20)

    def test_refines_pose_in_atlas_coordinates_without_changing_meshes(self):
        points = np.array([[0, 0, 1], [.9, 0, 1], [.1, .5, 1], [0, .2, 1.7]])
        # Turn 90 degrees right, then translate. The initial guess is 10 cm off.
        rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        translation = [.3, -.1, .4]
        self.save(self.moving, points)
        self.save(self.reference, points @ rotation.T + translation)
        files = [self.reference, self.moving]
        originals = [p.read_bytes() for p in files]
        saved = self.reference.with_suffix(".txt")
        result = self.align("--guess", ".2", "-.1", ".4", "90", "--save-transform", saved)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("0.00% -> 100.00% (4/4)", result.stdout)
        matrix = np.loadtxt(result.stdout.splitlines()[-4:])
        expected = np.eye(4)
        expected[:3, :3] = rotation
        expected[:3, 3] = translation
        np.testing.assert_allclose(matrix, expected, atol=1e-6)
        np.testing.assert_allclose(np.loadtxt(saved), expected, atol=1e-6)
        self.assertNotEqual(self.align("--save-transform", saved).returncode, 0)
        self.assertEqual(originals, [p.read_bytes() for p in files])

    def test_no_matches_and_invalid_guess_are_not_success(self):
        points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 2]])
        self.save(self.reference, points)
        self.save(self.moving, points + [5, 0, 0])
        result = self.align()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Too few coarse matches", result.stderr)
        for bad in ("nan", "20cm", "inf"):
            self.assertNotEqual(self.align("--guess", bad, "0", "0", "0").returncode, 0)
