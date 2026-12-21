import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tum_walk import project, reference_path
from odometry import track


class RealDepthTests(unittest.TestCase):
    def test_units_axes_and_holes(self):
        raw = np.zeros((480, 640), dtype=np.uint16)
        raw[5, 5] = 10000
        points = project(raw)
        np.testing.assert_allclose(points[0], [(5-325.1)*2/520.9, (249.7-5)*2/521, 2])
        self.assertTrue(np.isnan(points[1:]).all())

    def test_duplicate_timestamp_and_rotated_origin(self):
        q = Rotation.from_euler("y", [[90], [0], [110]], degrees=True).as_quat()
        truth = np.column_stack(([0, 0, .02], [[1,0,0], [9,0,0], [1,0,-2]], q))
        path = reference_path(np.array([0, .01]), truth)
        np.testing.assert_allclose(path, [[0,0,0], [1,0,np.deg2rad(10)]], atol=1e-12)

    def test_missing_reference_interval(self):
        truth = np.array([[0,0,0,0,0,0,0,1], [.5,1,0,0,0,0,0,1]])
        with self.assertRaisesRegex(ValueError, "gap"):
            reference_path(np.array([.25]), truth)

    def test_partial_and_empty_scans(self):
        raw = np.full((480, 640), 10000, dtype=np.uint16)
        raw[:, :160] = 0
        scan = project(raw)
        np.testing.assert_allclose(track([scan, scan], surfaces=True), 0, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "valid depth"):
            track([scan, np.full_like(scan, np.nan)], surfaces=True)
