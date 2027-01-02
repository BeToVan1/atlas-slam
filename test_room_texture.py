from pathlib import Path
import struct
import tempfile
import unittest

import cv2
import numpy as np

from room_texture import choose_photos, photo_scores, texture_capacity, texture_mesh
from surface_view import write_viewer


class TextureTests(unittest.TestCase):
    def test_fine_mesh_requires_larger_tables_to_keep_the_same_photo_count(self):
        self.assertEqual(texture_capacity(2_800_000, 640, 400), 7)
        self.assertGreaterEqual(texture_capacity(2_800_000, 640, 400, table_mib=512), 42)
        with self.assertRaises(ValueError):
            texture_capacity(1000, 640, 400, table_mib=0)

    def test_occlusions_and_missing_depth(self):
        pose = np.eye(4)[:3]
        mm = np.full((32, 32), 2000, np.uint16)
        mm[16, 20] = 0
        points = np.array([[0, 0, 2], [0, 0, 3], [0, 0, -2], [1, 0, 2], [10, 0, 2]])
        scores = photo_scores(points, pose, [8, 8, 16, 16], mm)
        self.assertGreater(scores[0], 0)
        np.testing.assert_array_equal(scores[1:], 0)

    def test_neighbor_votes_never_override_visibility(self):
        faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
        scores = np.array([[1, 0], [0, .01], [0, 0]])
        np.testing.assert_array_equal(choose_photos(faces, scores), [0, 1, -1])

    def test_shared_photo_wins_over_a_slightly_better_isolated_match(self):
        faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]])
        scores = np.array([[1, 0], [1, .1], [.9, 1], [1, .1]], np.float32)
        np.testing.assert_array_equal(choose_photos(faces, scores), [0, 0, 0, 0])

    def test_two_photos_split_a_seam_without_changing_positions(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            scan = folder / "test.room"
            with scan.open("wb") as f:
                f.write(struct.pack("<4sii4d", b"ATR1", 64, 64, 32, 32, 32, 32))
                for i in range(2):
                    f.write(struct.pack("<Q12d", i, *np.eye(4)[:3].ravel()))
                    mm = np.zeros((64, 64), "<u2")
                    mm[:, 32*i:32*(i+1)] = 2000
                    f.write(mm.tobytes())
                    image = np.full((64, 64, 3), (20, 60, 240), dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(folder / f"color_{i}.png"), image))
            xyz = np.array([[-1, 0, -2], [0, -1, -2], [0, 1, -2], [1, 0, -2]], "<f4")
            faces = np.array([[0, 1, 2], [1, 3, 2]], "<u4")
            colors = np.full((4, 3), (240, 60, 20), dtype=np.uint8)
            mapped, rgb, uv, atlas = texture_mesh((xyz, xyz, faces), colors, scan, folder)
            np.testing.assert_array_equal(mapped[0][mapped[2]], xyz[faces])
            self.assertEqual(len(uv), 6)
            self.assertTrue(np.all(uv[mapped[2][0], 0] < 64*16))
            self.assertTrue(np.all(uv[mapped[2][1], 0] >= 64*16))
            np.testing.assert_array_equal(atlas[32, 28], colors[0])
            np.testing.assert_array_equal(atlas[0, 0], 0)
            page = folder / "test.html"
            write_viewer(mapped, page, colors=rgb, scan=scan, texture=(uv, atlas))
            self.assertNotIn("@TEXTURE@", page.read_text(encoding="utf-8"))
            with self.assertRaises(ValueError):
                write_viewer(mapped, page, colors=rgb, scan=scan, texture=(uv[:-1], atlas))
