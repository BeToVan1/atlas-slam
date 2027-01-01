"""Offline pose graph checks with a textured cylinder and known camera turns."""
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from room_scan import BIN
from color_room import reconstruct
from surface_view import camera_path, read_obj

REFINE = BIN / "atlas_refine.exe"


def record_cylinder(folder, count, blank=False):
    # View the inside of a textured cylinder of radius 2 m from its center.
    w, h, f = 320, 200, 245
    y, x = np.indices((h, w))
    ray = (x - w/2) / f
    depth = 2 / np.sqrt(1 + ray**2)
    texture = np.random.default_rng(40).integers(256, size=(h, 1440), dtype=np.uint8)
    if blank:
        texture.fill(0)
    v = (h/2 + (y - h/2) * depth/2).astype(np.float32)
    with (folder / "depth.room").open("wb") as data, (folder / "frames.csv").open("w") as index:
        data.write(struct.pack("<4sii4d", b"ATR1", w, h, f, f, w/2, h/2))
        index.write("room_index,depth_sequence,depth_us,color_us,color_file\n")
        for i in range(count):
            # Simulate 5 degrees of accumulated yaw error per revolution.
            true_yaw = np.deg2rad(10 * i)
            tracked = true_yaw * 355/360
            c, s = np.cos(tracked), np.sin(tracked)
            data.write(struct.pack("<Q12d", i, c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0))
            data.write(np.rint(depth * 1000).astype("<u2").tobytes())
            u = (np.rad2deg(np.arctan(ray) + true_yaw) * 4).astype(np.float32)
            photo = cv2.remap(texture, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            name = f"color_{i}.png"
            if not cv2.imwrite(str(folder / name), photo):
                raise OSError(name)
            index.write(f"{i},{i},{i*100000},{i*100000},{name}\n")


@unittest.skipUnless(REFINE.exists(), "Build atlas_refine in Release")
class RefineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.scan = self.folder / "depth.room"
        self.index = self.folder / "frames.csv"
        self.output = self.folder / "refined.room"

    def refine(self):
        return subprocess.run([REFINE, self.folder, self.output], capture_output=True,
                              text=True, timeout=90)

    def test_full_turn_corrects_intermediate_poses_and_preserves_measurements(self):
        record_cylinder(self.folder, 37)
        original = self.scan.read_bytes()
        result = self.refine()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("First-to-last visual match retained", result.stdout)
        poses = np.array(camera_path(self.output, False)["poses"]).reshape(-1, 3, 4)
        yaw = np.rad2deg(np.unwrap(np.arctan2(poses[:, 0, 2], poses[:, 2, 2])))
        self.assertLess(abs(yaw[18] - 180), 2.5)
        self.assertLess(abs(yaw[-1] - 360), 1)
        corrected = self.output.read_bytes()
        self.assertEqual(self.scan.read_bytes(), original)
        self.assertEqual(corrected[:44+104], original[:44+104])
        stride = 104 + 320 * 200 * 2
        for offset in range(44, len(original), stride):
            self.assertEqual(original[offset:offset+8], corrected[offset:offset+8])
            self.assertEqual(original[offset+104:offset+stride], corrected[offset+104:offset+stride])
        self.assertNotEqual(self.refine().returncode, 0)
        self.assertEqual(self.output.read_bytes(), corrected)

    def test_partial_turn_does_not_snap_back_to_start(self):
        record_cylinder(self.folder, 12)
        result = self.refine()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("First-to-last visual match absent", result.stdout)
        self.assertIn("Loop matches retained: 0", result.stdout)
        last = camera_path(self.output, False)["poses"][-1]
        self.assertAlmostEqual(np.rad2deg(np.arctan2(last[2], last[10])), 110, delta=2)

    def test_overshoot_with_blank_last_photo_uses_earlier_overlap(self):
        record_cylinder(self.folder, 40)
        # A valid return to the starting view precedes the final, unusable photo.
        self.assertTrue(cv2.imwrite(str(self.folder / "color_39.png"),
                                    np.zeros((200, 320), np.uint8)))
        result = self.refine()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("First-to-last visual match absent", result.stdout)
        self.assertRegex(result.stdout, r"Loop matches retained: [1-9]")
        poses = np.array(camera_path(self.output, False)["poses"]).reshape(-1, 3, 4)
        yaw = np.rad2deg(np.unwrap(np.arctan2(poses[:, 0, 2], poses[:, 2, 2])))
        self.assertLess(abs(yaw[36] - 360), 1)
        self.assertLess(abs(yaw[-1] - 390), 1)

    def test_no_visual_support_or_inconsistent_index(self):
        record_cylinder(self.folder, 3, blank=True)
        self.assertIn("No reliable visual matches", self.refine().stderr)
        self.index.write_text(self.index.read_text().replace("color_1", "color_2"))
        self.assertIn("does not match", self.refine().stderr)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless((BIN / "atlas_room.exe").exists(), "Build atlas_room in Release")
    def test_rgb_foreground_survives_conflicting_background(self):
        # Two hits at the near plane and three beyond it in the same voxel block.
        # Full-weight free space erases the near crossing. Reduced weight keeps it.
        with self.scan.open("wb") as data, self.index.open("w") as index:
            data.write(struct.pack("<4sii4d", b"ATR1", 96, 80, 90, 90, 48, 40))
            index.write("room_index,depth_sequence,depth_us,color_us,color_file\n")
            for i, depth in enumerate([740, 740, 880, 880, 880]):
                data.write(struct.pack("<Q12d", i, *np.eye(4)[:3].ravel()))
                data.write(np.full((80, 96), depth, "<u2").tobytes())
                image = np.full((80, 96, 3), (19, 72, 231), np.uint8)
                self.assertTrue(cv2.imwrite(str(self.folder / f"color_{i}.png"), image))
                index.write(f"{i},{i},{i},{i},color_{i}.png\n")
        for preserve in (False, True):
            obj = self.folder / f"plane_{preserve}.obj"
            cmd = [BIN / "atlas_room.exe", self.scan, obj, "--rgb", self.folder]
            if preserve:
                cmd.append("--preserve-near")
            result = subprocess.run(cmd, capture_output=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)
            (xyz, _, _), colors = read_obj(obj, with_colors=True)
            self.assertEqual(bool(np.any(-xyz[:, 2] < .8)), preserve)
            self.assertTrue(np.any(np.abs(-xyz[:, 2] - .88) < .02))
            self.assertTrue(np.all(np.abs(colors.astype(int) - [231, 72, 19]) <= 1))

    @unittest.skipUnless((BIN / "atlas_room.exe").exists(), "Build atlas_room in Release")
    def test_colored_reconstruction_wraps_around_and_preserves_rgb_order(self):
        record_cylinder(self.folder, 37)
        for photo in self.folder.glob("color_*.png"):
            texture = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
            # Distinct red and blue values make reversed channels easy to detect.
            bgr = cv2.merge([np.full_like(texture, 19), texture, np.full_like(texture, 231)])
            self.assertTrue(cv2.imwrite(str(photo), bgr))
        original = self.scan.read_bytes()
        output = self.folder / "model"
        viewer = reconstruct(self.folder, output)
        (xyz, _, _), colors = read_obj(output / "model.obj", with_colors=True)
        self.assertTrue(np.all(np.abs(colors[:, 0].astype(int) - 231) <= 1))
        self.assertTrue(np.all(np.abs(colors[:, 2].astype(int) - 19) <= 1))
        radii = np.linalg.norm(xyz[:, [0, 2]], axis=1)
        self.assertLess(np.median(np.abs(radii - 2)), .03)
        angles = np.arctan2(xyz[:, 0], -xyz[:, 2])
        self.assertTrue(np.all(np.histogram(angles, bins=36, range=(-np.pi, np.pi))[0] > 0))
        self.assertEqual(len(camera_path(output / "refined.room", False)["poses"]), 37)
        self.assertIn("Fused camera color", viewer.read_text(encoding="utf-8"))
        self.assertEqual(self.scan.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            reconstruct(self.folder, output)
