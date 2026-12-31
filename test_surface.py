"""Exercise the actual C++ surface path with known depth steps and dropouts."""
import base64
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from surface_view import export, read_obj, registered_colors


EXE = Path(__file__).parent / "build/live/Release/atlas_surface.exe"


class ColorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.clip = Path(temp.name) / "anchor.atlas"
        self.rgb = self.clip.with_suffix(".png")
        self.image = np.arange(5*7*3, dtype=np.uint8).reshape(5, 7, 3)
        Image.fromarray(self.image).save(self.rgb)
        self.clip.write_bytes(b"ATLAS01\0F" + struct.pack("<Qii4d", 0, 7, 5, 4, 2, 3, 2)
                              + np.ones((5, 7), dtype="<f8").tobytes() + b"E")

    def test_registered_pixels_and_export(self):
        obj = self.clip.with_suffix(".obj")
        obj.write_text("v 0 0 -1\nv 1 1 -2\nv -.5 0 -1\n" + "vn 0 0 1\n"*3 + "f 1 2 3\n")
        html = obj.with_suffix(".html")
        export(obj, html, rgb=self.rgb, reference=self.clip)
        expected = self.image[[2, 1, 2], [3, 5, 1]]
        payload = base64.b64encode(expected.tobytes()).decode("ascii")
        self.assertIn(f"decode('{payload}',Uint8Array)", html.read_text(encoding="utf-8"))

    def test_rejects_wrong_grid_and_invalid_projections(self):
        for point in ([0, 0, 0], [0, 0, 1], [-1, 0, -1], [0, -2, -1]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                registered_colors(np.array([point]), self.rgb, self.clip)
        Image.fromarray(self.image[:-1]).save(self.rgb)
        with self.assertRaisesRegex(ValueError, "frame size"):
            registered_colors(np.array([[0, 0, -1]]), self.rgb, self.clip)

    def test_requires_a_single_view_with_calibration(self):
        for args in (dict(rgb=self.rgb), dict(reference=self.clip),
                     dict(rgb=self.rgb, reference=self.clip, room=True)):
            with self.assertRaises(ValueError):
                export(self.clip.with_suffix(".obj"), self.clip.with_suffix(".html"), **args)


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

    def reconstruct(self, crop=(0, 0, 64, 48), near=.5, far=2, align=False, adaptive=False,
                    consensus=False, neighbors=False, fill=False):
        args = [EXE, self.clip, self.mesh, *map(str, crop), str(near), str(far)]
        if align:
            args.append("--align")
        if adaptive:
            args.append("--adaptive-edges")
        if consensus:
            args.append("--adaptive-consensus")
        if neighbors:
            args.append("--adaptive-neighbors")
        if fill:
            args.append("--fill-small-gaps")
        return subprocess.run(args, capture_output=True, text=True, timeout=20)

    def test_short_gaps_on_a_known_plane(self):
        # Withhold a six-pixel stripe from a known flat surface in both orientations.
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                frames = np.full((3, 48, 64), 1.5)
                if vertical:
                    frames[:, :, 25:31] = 0
                else:
                    frames[:, 20:26, :] = 0
                self.record(frames)
                result = self.reconstruct(fill=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                points, _, faces = read_obj(self.mesh)
                self.assertEqual(len(faces), 2 * 47 * 63)
                np.testing.assert_allclose(points[:, 2], -1.5, atol=1e-5)
                self.mesh.unlink()

    def test_gap_limit_and_depth_jump(self):
        # At 3 m adaptive edges would permit 5 cm, but interpolation must not.
        for gap, jump in [(7, 0.), (2, .05)]:
            with self.subTest(gap=gap):
                frames = np.full((3, 48, 64), 3.)
                frames[:, :, 24:24+gap] = 0
                frames[:, :, 24+gap:] += jump
                self.record(frames)
                result = self.reconstruct(far=4, fill=True, adaptive=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                _, _, faces = read_obj(self.mesh)
                self.assertEqual(len(faces), 2 * 47 * (62-gap))
                self.mesh.unlink()

    def test_gap_estimates_cannot_seed_another_gap(self):
        frames = np.ones((3, 48, 64))
        frames[:, 22:27, 20:40] = 0
        # The notches fill horizontally. Reusing those estimates would shrink
        # the middle columns' seven-pixel gap to five and wrongly fill them.
        frames[:, 21:28, 29:31] = 0
        self.record(frames)
        result = self.reconstruct(fill=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        points, _, _ = read_obj(self.mesh)
        self.assertEqual(len(points), 64 * 48 - 2 * 5)

    def test_conflicting_gap_estimates_leave_a_hole(self):
        # Left and right suggest 1 m, above and below suggest 1.5 m.
        frames = np.ones((3, 48, 64))
        # Six columns keep each strip above the 130-triangle cleanup threshold.
        frames[:, :, 29:35] = 1.5
        frames[:, 22:26, 29:35] = 0
        self.record(frames)
        result = self.reconstruct(fill=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        points, _, _ = read_obj(self.mesh)
        self.assertEqual(len(points), 64 * 48 - 6 * 4)

    def test_adaptive_consensus_requires_repeated_depth(self):
        # Nine frames require at least three readings and two close to the median.
        for z, delta, enabled, expected in [
            (3., .05, False, False), (3., .05, True, True),
            (1., .05, True, False), (4., .09, True, False),
        ]:
            with self.subTest(z=z, delta=delta, enabled=enabled):
                frames = np.zeros((9, 48, 64))
                frames[:3] = np.array([z-delta, z, z+delta])[:, None, None]
                self.record(frames)
                result = self.reconstruct(far=5, consensus=enabled)
                if expected:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    points, _, _ = read_obj(self.mesh)
                    np.testing.assert_allclose(points[:, 2], -z, atol=1e-5)
                    self.mesh.unlink()
                else:
                    self.assertIn("No surface", result.stderr)

    def test_adaptive_neighbors_can_blur_a_small_step(self):
        # Keep triangle acceptance fixed. Only averaging across the seam can join it.
        for z, gap, enabled, joined in [
            (3., .05, False, False), (3., .05, True, True),
            (1., .05, True, False), (2., .041, True, False), (4., .09, True, False),
        ]:
            with self.subTest(z=z, gap=gap, enabled=enabled):
                frames = np.full((3, 48, 64), z)
                frames[:, :, 32:] += gap
                self.record(frames)
                result = self.reconstruct(far=5, neighbors=enabled)
                self.assertEqual(result.returncode, 0, result.stderr)
                _, _, triangles = read_obj(self.mesh)
                self.assertEqual(len(triangles), 2 * 47 * (63 if joined else 62))
                self.mesh.unlink()

    def test_adaptive_filters_do_not_fill_under_observed_pixels(self):
        frames = np.full((9, 48, 64), 3.)
        frames[2:, :, 32] = 0
        self.record(frames)
        result = self.reconstruct(far=5, adaptive=True, consensus=True, neighbors=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        _, _, triangles = read_obj(self.mesh)
        self.assertEqual(len(triangles), 2 * 47 * 61)

    def test_adaptive_edges_use_nearest_depth_and_cap(self):
        # Two flat halves. Joining the seam adds two triangles for each row of quads.
        for front, gap, adaptive, joined in [
            (1., .035, True, False),   # Retain the near-field limit.
            (2., .035, True, True),    # 4 cm at 2 m.
            (2., .041, True, False),   # The farther side would permit this jump.
            (3., .07, False, False),   # Default still rejects it.
            (3., .07, True, True),     # Can also bridge a real 7 cm step.
            (4., .09, True, False),    # The 8 cm cap blocks larger jumps.
        ]:
            with self.subTest(front=front, gap=gap, adaptive=adaptive):
                frames = np.full((3, 48, 64), front)
                frames[:, :, 32:] += gap
                self.record(frames)
                result = self.reconstruct(far=5, adaptive=adaptive)
                self.assertEqual(result.returncode, 0, result.stderr)
                _, _, triangles = read_obj(self.mesh)
                self.assertEqual(len(triangles), 2 * 47 * (63 if joined else 62))
                self.mesh.unlink()

    def test_adaptive_edges_preserve_missing_depth(self):
        frames = np.full((3, 48, 64), 3.)
        frames[:, :, 32] = 0
        self.record(frames)
        result = self.reconstruct(far=5, adaptive=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        _, _, triangles = read_obj(self.mesh)
        self.assertEqual(len(triangles), 2 * 47 * 61)

    def test_alignment_follows_a_post_in_a_room(self):
        # Camera slides right 1 cm per frame. A post at 1 m shifts left
        # by one pixel per frame. The side walls and floor constrain ICP.
        y, x = np.indices((48, 64))
        frames = []
        for step in range(15):
            side = (40 - np.sign(x-32)*step) / np.maximum(1, abs(x-32))
            floor = 30 / np.maximum(1, abs(y-24))
            depth = np.minimum(np.minimum(side, floor), 2.5)
            depth[abs(x-32+step) <= 4] = 1.
            frames.append(depth)
        self.record(frames)
        result = self.reconstruct(near=.95, far=1.05, align=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Aligned 15/15", result.stdout)
        points, _, _ = read_obj(self.mesh)
        self.assertAlmostEqual(points[:, 0].mean(), 0., delta=.01)
        self.assertGreater(np.ptp(points[:, 1]), .4)

        # A dropout must not count as evidence or shift the crop to a new anchor.
        self.mesh.unlink()
        frames[5] = np.zeros((48, 64))
        self.record(frames)
        result = self.reconstruct(near=.95, far=1.05, align=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Aligned 14/15", result.stdout)
        points, _, _ = read_obj(self.mesh)
        self.assertAlmostEqual(points[:, 0].mean(), 0., delta=.01)

    def test_alignment_requires_the_first_view(self):
        frames = np.ones((4, 48, 64))
        frames[0] = 0
        self.record(frames)
        result = self.reconstruct(align=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot anchor alignment", result.stderr)
        self.assertFalse(self.mesh.exists())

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
        for key in ["@VERTICES@", "@TRIANGLES@", "@NORMALS@", "@RGB@"]:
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
