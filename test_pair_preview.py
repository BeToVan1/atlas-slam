import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pair_preview import combine, estimate_pose, matches


class PairTests(unittest.TestCase):
    def test_roll_translation_and_bad_matches(self):
        # Synthetic pixel matches isolate the pose estimate from feature detection.
        k = np.array([[200., 0, 160], [0, 200, 160], [0, 0, 1]])
        u, v = np.meshgrid(np.arange(60, 261, 40), np.arange(60, 261, 40))
        p = np.column_stack((u.ravel(), v.ravel())).astype(float)
        z = np.linspace(1., 3., len(p))
        depth = np.zeros((320, 320))
        depth[v.ravel(), u.ravel()] = z
        xyz = np.column_stack(((p - 160) / 200, np.ones(len(p)))) * z[:, None]
        q = cv2.projectPoints(xyz, np.array([0., 0., np.pi/2]),
                              np.array([.05, -.02, .1]), k, None)[0][:, 0]
        q[:5] = q[5:10]  # Five false matches should not drag the pose.
        snap = (np.zeros_like(depth), depth, k)
        with patch("pair_preview.matches", return_value=(p, q)):
            rotation, t = estimate_pose(snap, snap)
        np.testing.assert_allclose(rotation, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-5)
        np.testing.assert_allclose(t, [.05, .02, -.1], atol=1e-5)
        # Doubling the input image changes feature coordinates but not calibration.
        with patch("pair_preview.matches", return_value=(2*p+.5, 2*q+.5)):
            scaled_rotation, scaled_t = estimate_pose(snap, snap, double_scale=True)
        np.testing.assert_allclose(scaled_rotation, rotation, atol=1e-5)
        np.testing.assert_allclose(scaled_t, t, atol=1e-5)

    def test_blank_photos_do_not_produce_a_pose(self):
        blank = np.zeros((100, 100), np.uint8)
        with self.assertRaisesRegex(ValueError, "details"):
            matches(blank, blank)

    def test_adds_only_new_faces_and_keeps_colors(self):
        xyz = np.array([[0., 0., -1.], [1., 0., -1.], [0., -1., -1.]])
        normals = np.tile([0., 0., 1.], (3, 1))
        faces = np.array([[0, 1, 2]], dtype=np.uint32)
        colors = np.eye(3, dtype=np.uint8) * 255
        view = xyz, normals, faces, colors
        for t in ([0., 0., 0.], [0., 0., 2.]):
            with self.assertRaisesRegex(ValueError, "No additional"):
                combine(view, view, np.eye(3), t, np.eye(3))
        # One shared corner. Preserve the second face and its original RGB order.
        mesh, rgb = combine(view, view, np.eye(3), [1., 0., 0.], np.eye(3))
        np.testing.assert_array_equal(mesh[2], [[0, 1, 2], [3, 4, 5]])
        np.testing.assert_array_equal(mesh[0][:3], xyz)
        np.testing.assert_array_equal(mesh[0][3:], xyz + [1., 0., 0.])
        np.testing.assert_array_equal(rgb, np.vstack([colors, colors]))

    def test_third_view_respects_previous_coverage_and_camera_depth(self):
        xyz = np.array([[0., 0., -1.], [1., 0., -1.], [0., -1., -1.]])
        normals = np.tile([0., 0., 1.], (3, 1))
        colors = np.eye(3, dtype=np.uint8) * 255
        view = xyz, normals, np.array([[0, 1, 2]], dtype=np.uint32), colors
        lens = np.eye(3)
        # These points project to negative columns outside the reference.
        pair, rgb = combine(view, view, np.eye(3), [-4., 0., 0.], lens)
        first = (*pair, rgb)
        with self.assertRaisesRegex(ValueError, "No additional"):
            combine(first, view, np.eye(3), [-4., 0., 0.], lens)
        with self.assertRaisesRegex(ValueError, "No additional"):
            combine(first, view, np.eye(3), [4., 0., -1.], lens, depth_range=(1.5, 2.5))
        photo = np.full((3, 3, 3), 42, dtype=np.uint8)
        mesh, all_rgb = combine(first, view, np.eye(3), [2., 0., 0.], lens,
                                depth_range=(.5, 1.5), reference_rgb=photo)
        np.testing.assert_array_equal(mesh[0][:6], pair[0])
        np.testing.assert_array_equal(mesh[2][:2], pair[2])
        np.testing.assert_array_equal(all_rgb[:6], rgb)
        np.testing.assert_array_equal(all_rgb[6:], [[42]*3, colors[1], [42]*3])
        np.testing.assert_array_equal(colors, np.eye(3, dtype=np.uint8)*255)
