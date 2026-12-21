import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from compare_tum import BIN, score, write_clip
from live_view import scans
from tum_walk import project, reference_poses


class ComparisonTests(unittest.TestCase):
    def test_vertical_and_pitch_basis_change(self):
        # In TUM coordinates moving up decreases Y and positive X rotation looks up.
        q = Rotation.from_euler("x", [[0], [30]], degrees=True).as_quat()
        data = np.column_stack(([0, .02], [[0, 0, 0], [0, -1, 0]], q))
        pos, rot = reference_poses(np.array([0, .02]), data)
        np.testing.assert_allclose(pos[1], [0, 1, 0])
        np.testing.assert_allclose(rot[1].apply([0, 0, 1]), [0, .5, np.sqrt(.75)])

    def test_rotation_and_position_are_distinct(self):
        p = np.zeros((1, 3))
        rot = Rotation.from_euler("y", [[90]], degrees=True)
        result = score((p, Rotation.identity(1)), (p, rot, []), [np.array([[0, 0, 1.]])])
        np.testing.assert_allclose(result[0], [0, 0, 90, 100*np.sqrt(2), 90])

    def test_pure_vertical_error(self):
        r = Rotation.identity(1)
        result = score((np.zeros((1, 3)), r), (np.array([[0, .1, 0]]), r, []),
                       [np.array([[0, 0, 2.]])])
        np.testing.assert_allclose(result[0], [0, 10, 0, 10, 0])

    @unittest.skipUnless((BIN / "atlas.exe").exists(), "Build the Release geometry tools first")
    def test_recorded_projection_matches_original(self):
        with TemporaryDirectory() as folder:
            png, clip = Path(folder)/"frame.png", Path(folder)/"sample.atlas"
            raw = np.full((480, 640), 10000, dtype=np.uint16)
            raw[5, 5] = 0
            Image.fromarray(raw).save(png)
            write_clip([png], clip)
            (_, actual), = scans(clip, exe=BIN / "atlas.exe")
            np.testing.assert_allclose(actual, np.nan_to_num(project(raw)), atol=1e-12)
