"""End-to-end checks of the ATLAS room recorder and Open3D fusion."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from room_scan import BIN
from surface_view import camera_path, export, read_obj

ROOM = BIN / "atlas_room.exe"
TRACK = BIN / "atlas_track.exe"


@unittest.skipUnless(ROOM.exists() and TRACK.exists(), "Build atlas_room and atlas_track in Release")
class RoomTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scan = Path(temp.name) / "scan.room"
        self.obj = self.scan.with_suffix(".obj")

    def run_tool(self, *command):
        return subprocess.run(command, capture_output=True, timeout=40,
                              env=dict(os.environ, OMP_NUM_THREADS="4"))

    def stationary_clip(self):
        clip = self.scan.with_suffix(".atlas")
        y, x = np.indices((80, 120))
        # Front wall, side wall and floor constrain the camera pose.
        wall = np.minimum(1.25, 100 * .42 / np.maximum(59.5-x, 1))
        wall = np.minimum(wall, 100 * .32 / np.maximum(y-39.5, 1))
        with clip.open("wb") as f:
            f.write(b"ATLAS01\0")
            for i in range(10):
                f.write(struct.pack("<cQii4d", b"F", i, 120, 80, 100, 100, 59.5, 39.5))
                depth = wall.copy()
                # Isolate a small patch with a gap so the mesh cannot join it to the wall.
                depth[16:48, 24:56] = 0
                depth[24:40, 32:48] = 1.0
                if i == 1:
                    depth.fill(0)  # Rejected in both reconstructions.
                if i in (4, 9):
                    depth.fill(0)
                    # One correct reading and one deliberate error per pixel.
                    depth[23:38, 62:104] = 1.25 if i == 4 else 3.
                f.write(depth.astype("<f8").tobytes())
            f.write(b"E")
        return clip

    def test_truncation_comparison_keeps_grid_and_evaluation_fixed(self):
        clip = self.stationary_clip()
        folder = self.scan.parent / "trial"
        command = (ROOM, "--stationary-check", clip, folder, "--compare-truncation")
        self.assertNotEqual(self.run_tool(*command, "--compare-cleanup").returncode, 0)
        self.assertFalse(folder.exists())
        result = self.run_tool(*command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count(b"TSDF voxel storage: 64000000 x "), 8)
        for cm in (4, 6, 10, 14):
            grid = f"2 cm voxels, {cm} cm truncation".encode()
            self.assertEqual(result.stdout.count(grid), 2)
            for mode in ("fixed", "icp"):
                name = mode if cm == 10 else f"{mode}_trunc{cm}cm"
                self.assertTrue((folder / (name + ".obj")).is_file())
                self.assertIn(f"{name} min_triangles=195 ".encode(), result.stdout)
                self.assertIn(f"{name}: samples=1260 coverage=100% within_10cm=50%".encode(),
                              result.stdout)

    def test_stationary_check_uses_matching_frames_and_scores_only_holdout(self):
        clip = self.stationary_clip()
        folder = self.scan.parent / "trial"
        result = self.run_tool(ROOM, "--stationary-check", clip, folder, "--compare-cleanup")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"Used 7/8 training frames, held out 2", result.stdout)
        self.assertIn(b"median: samples=1260 coverage=100% within_10cm=50%", result.stdout)
        for name in ("fixed", "icp"):
            sizes = []
            for suffix, limit in [("_min0", 0), ("_min20", 20), ("_min80", 80), ("", 195)]:
                variant = name + suffix
                self.assertIn(f"{variant} min_triangles={limit} components=".encode(), result.stdout)
                _, _, triangles = read_obj(folder / (variant + ".obj"))
                sizes.append(len(triangles))
            self.assertEqual(sizes, sorted(sizes, reverse=True))
            self.assertGreater(sizes[0], sizes[-1])
            data = (folder / (name + ".room")).read_bytes()
            stride = 104 + 120*80*2
            ids = [struct.unpack_from("<Q", data, i)[0] for i in range(44, len(data), stride)]
            self.assertEqual(ids, [0, 2, 3, 5, 6, 7, 8])
            for stage in (name + "_before_cleanup", name + "_after_pruning", name):
                self.assertIn((stage + ": samples=1260 coverage=100% within_10cm=50%").encode(),
                              result.stdout)
        # Never overwrite a previous result.
        self.assertNotEqual(self.run_tool(ROOM, "--stationary-check", clip, folder).returncode, 0)

    def test_two_walls(self):
        # Facing +Z at the origin, then facing +X at x=.4 and y=.25.
        right = np.array([[0, 0, 1, .4], [0, 1, 0, .25], [-1, 0, 0, 0]])
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 80, 60, 70, 70, 39.5, 29.5))
            for seq, (pose, mm) in enumerate([(np.eye(3, 4), 1200), (right, 1600), (right, 1600)]):
                f.write(struct.pack("<Q12d", seq, *pose.ravel()))
                f.write(np.full((60, 80), mm, dtype="<u2").tobytes())
        result = self.run_tool(ROOM, self.scan, self.obj)
        self.assertEqual(result.returncode, 0, result.stderr)
        xyz, normals, _ = read_obj(self.obj)
        front, side = xyz[:, 0] < 1, xyz[:, 0] > 1
        self.assertGreater(front.sum(), 200)
        self.assertGreater(side.sum(), 200)
        # Only the side wall lies outside the initial image.
        self.assertIn(f"field of view: {side.sum()}/{len(xyz)} ".encode(), result.stdout)
        np.testing.assert_allclose(xyz[front, 2], -1.2, atol=.01)
        np.testing.assert_allclose(xyz[side, 0], 2., atol=.01)
        self.assertAlmostEqual(xyz[side, 1].mean(), .25, delta=.03)
        self.assertGreater(normals[front, 2].mean(), .99)
        self.assertLess(normals[side, 0].mean(), -.99)
        html = self.obj.with_suffix(".html")
        export(self.obj, html, room=True)
        page = html.read_text(encoding="utf-8")
        self.assertIn("ROOM SCAN", page)
        self.assertIn("const room=true", page)
        self.assertNotEqual(self.run_tool(ROOM, self.scan, self.obj).returncode, 0)

    def test_first_view_uses_recorded_pose_and_original_lens(self):
        # A translated camera looking right. This wall is entirely in the
        # starting image but outside the field of a camera at the world origin.
        pose = np.array([[0, 0, 1, .3], [0, 1, 0, .4], [-1, 0, 0, .7]])
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 160, 120, 140, 140, 79.5, 59.5))
            for seq in range(4):
                f.write(struct.pack("<Q12d", seq, *pose.ravel()))
                f.write(np.full((120, 160), 1200, dtype="<u2").tobytes())
        result = self.run_tool(ROOM, self.scan, self.obj, "--consensus")
        self.assertEqual(result.returncode, 0, result.stderr)
        vertices, _, _ = read_obj(self.obj)
        self.assertIn(f"field of view: 0/{len(vertices)} ".encode(), result.stdout)
        self.assertIn(b"TSDF voxel storage: 16777216 x ", result.stdout)

    def test_fine_grid_preserves_wall_scale_and_rejects_small_island(self):
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 160, 120, 150, 150, 79.5, 59.5))
            depth = np.zeros((120, 160), dtype="<u2")
            depth[:, :75] = 1000
            # A separate 16 cm square is below the cleanup cutoff at both resolutions.
            depth[48:72, 108:132] = 1000
            for seq in range(3):
                f.write(struct.pack("<Q12d", seq, *np.eye(3, 4).ravel()))
                f.write(depth.tobytes())
        sizes = []
        for flags, spacing in [([], .03125), (["--fine"], .02)]:
            out = self.obj.with_name(f"wall{len(sizes)}.obj")
            result = self.run_tool(ROOM, self.scan, out, *flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            xyz, _, faces = read_obj(out)
            np.testing.assert_allclose(xyz[:, 2], -1., atol=.01)
            self.assertLess(xyz[:, 0].max(), 0)
            # filterDepth skips the outer pixel on each edge. Allow for voxel
            # corners outside the image and smoothing near the boundary.
            visible_height = (120 - 2) / 150
            height = np.ptp(xyz[:, 1])
            self.assertGreater(height, visible_height - 3 * spacing)
            self.assertLessEqual(height, .8)
            sizes.append(len(faces))
        self.assertGreater(sizes[1], 2 * sizes[0])

    def test_sparse_wall_keeps_meter_scale_across_block_boundaries(self):
        # A stationary wall spans negative and positive block indices. Its
        # distance must stay in meters even when the camera moves forward.
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 160, 120, 150, 150, 79.5, 59.5))
            for seq in range(5):
                pose = np.eye(3, 4)
                pose[2, 3] = .05 * seq
                f.write(struct.pack("<Q12d", seq, *pose.ravel()))
                f.write(np.full((120, 160), 1250 - 50*seq, dtype="<u2").tobytes())
        for other in ("--consensus", "--preserve-near", "--panorama", "--sparse"):
            result = self.run_tool(ROOM, self.scan, self.obj, "--sparse", other)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(self.obj.exists())
        for flags, cm in [([], 2), (["--fine"], 1)]:
            out = self.obj.with_name(f"sparse{cm}.obj")
            result = self.run_tool(ROOM, self.scan, out, "--sparse", *flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"{cm} cm voxels".encode(), result.stdout)
            blocks = int(result.stdout.split(b"Allocated blocks: ")[1].splitlines()[0])
            self.assertGreater(blocks, 1)
            self.assertIn(f"TSDF voxel storage: {blocks * 16**3} x".encode(), result.stdout)
            xyz, _, faces = read_obj(out)
            np.testing.assert_allclose(xyz[:, 2], -1.25, atol=.01)
            self.assertLess(xyz[:, 0].min(), -.5)
            self.assertGreater(xyz[:, 0].max(), .5)
            # At least one triangle crosses the x=0 block boundary.
            xs = xyz[faces, 0]
            self.assertTrue(((xs.min(axis=1) < 0) & (xs.max(axis=1) > 0)).any())

    def test_consensus_uses_camera_motion_and_ignores_one_bad_view(self):
        # A fixed wall at Z=1.6. Forward motion changes the measured depth
        # by more than the matching tolerance. Comparing pixel values alone fails.
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 160, 120, 145, 145, 79.5, 59.5))
            for seq in range(15):  # Exercise the sliding window and final flush.
                pose = np.eye(3, 4)
                pose[2, 3] = .16 * (seq % 5)
                f.write(struct.pack("<Q12d", seq, *pose.ravel()))
                depth = np.full((120, 160), 1600 - 160*(seq % 5), dtype="<u2")
                depth[::2] = 0  # Stereo dropout stripes.
                if seq == 7:
                    depth.fill(500)
                f.write(depth.tobytes())
        result = self.run_tool(ROOM, self.scan, self.obj, "--consensus")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"15 views,", result.stdout)
        xyz, _, _ = read_obj(self.obj)
        self.assertGreater(len(xyz), 500)
        np.testing.assert_allclose(xyz[:, 2], -1.6, atol=.01)

    def test_consensus_leaves_unknown_space_empty(self):
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 160, 120, 145, 145, 79.5, 59.5))
            for seq in range(3):
                f.write(struct.pack("<Q12d", seq, *np.eye(3, 4).ravel()))
                depth = np.full((120, 160), 1500, dtype="<u2")
                depth[:, 60:100] = 0
                f.write(depth.tobytes())
        result = self.run_tool(ROOM, self.scan, self.obj, "--consensus")
        self.assertEqual(result.returncode, 0, result.stderr)
        xyz, _, faces = read_obj(self.obj)
        self.assertTrue((xyz[:, 0] < -.2).any() and (xyz[:, 0] > .2).any())
        self.assertGreater(np.abs(xyz[:, 0]).min(), .15)
        self.assertLess(np.ptp(xyz[faces, 0], axis=1).max(), .15)

    def test_minimum_depth_masks_only_closer_samples_before_fusion(self):
        # Two equal patches straddle the exact 50 cm cutoff by one millimeter.
        depth = np.full((120, 160), 500, dtype="<u2")
        depth[:, :80] = 499
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 160, 120, 100, 100, 79.5, 59.5))
            for seq in range(4):
                f.write(struct.pack("<Q12d", seq, *np.eye(3, 4).ravel()))
                f.write(depth.tobytes())
        original = self.scan.read_bytes()
        for mode in ([], ["--preserve-near"]):
            for cutoff in ([], ["--min-depth-cm", "50"]):
                with self.subTest(mode=mode, cutoff=cutoff):
                    out = self.scan.with_name(f"wall{len(mode)}{len(cutoff)}.obj")
                    result = self.run_tool(ROOM, self.scan, out, *mode, *cutoff)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    xyz, _, _ = read_obj(out)
                    self.assertGreater(xyz[:, 0].max(), .30)
                    if cutoff:
                        self.assertIn(b"In-range pixels: 50%", result.stdout)
                        self.assertGreater(xyz[:, 0].min(), -.03)
                    else:
                        self.assertLess(xyz[:, 0].min(), -.30)
        self.assertEqual(self.scan.read_bytes(), original)

    def test_invalid_minimum_depth_is_rejected_before_loading(self):
        for args in [[], ["24"], ["401"], ["50.5"], ["50cm"], ["50", "--min-depth-cm", "60"]]:
            with self.subTest(args=args):
                result = self.run_tool(ROOM, self.scan, self.obj, "--min-depth-cm", *args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"--min-depth-cm", result.stderr)
                self.assertFalse(self.obj.exists())

    def test_preserve_near_retains_confirmed_foreground(self):
        # Four views measure a close surface. Six give a conflicting background
        # reading there. The rest of the frame consistently sees the far wall.
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 160, 120, 145, 145, 79.5, 59.5))
            for seq in range(10):
                f.write(struct.pack("<Q12d", seq, *np.eye(3, 4).ravel()))
                depth = np.full((120, 160), 2000, dtype="<u2")
                if seq < 4:
                    depth[:, 40:120] = 1000
                f.write(depth.tobytes())
        for flag in ("--consensus", "--preserve-near"):
            with self.subTest(mode=flag):
                out = self.obj.with_name(flag[2:] + ".obj")
                result = self.run_tool(ROOM, self.scan, out, flag)
                self.assertEqual(result.returncode, 0, result.stderr)
                xyz, _, _ = read_obj(out)
                self.assertGreater(np.count_nonzero(np.abs(xyz[:, 2]+2.) < .03), 500)
                foreground = xyz[np.abs(xyz[:, 2]+1.) < .04]
                if flag == "--preserve-near":
                    self.assertGreater(len(foreground), 100)
                    self.assertLess(np.abs(foreground[:, 0]).max(), .32)
                else:
                    self.assertEqual(len(foreground), 0)

    def test_aligned_scans_share_volume_but_restart_frame_history(self):
        moving = self.scan.with_name("moving.room")
        matrix = self.scan.with_suffix(".txt")
        # In B the camera has moved 20 cm forward. In A that means 20 cm
        # to the right, plus 10 cm of translation between the two origins.
        transform = np.array([[0, 0, 1, .1], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])
        np.savetxt(matrix, transform)
        for path, z in [(self.scan, 0), (moving, .2)]:
            pose = np.eye(3, 4)
            pose[2, 3] = z
            with path.open("wb") as f:
                f.write(struct.pack("<4sii4d", b"ATR1", 80, 60, 70, 70, 39.5, 29.5))
                for seq in range(3):
                    f.write(struct.pack("<Q12d", seq, *pose.ravel()))
                    f.write(np.full((60, 80), 1200, dtype="<u2").tobytes())
        originals = [p.read_bytes() for p in (self.scan, moving)]
        args = [ROOM, self.scan, self.obj, "--sparse", "--add-scan", moving, matrix]
        result = self.run_tool(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"6 views,", result.stdout)
        xyz, _, _ = read_obj(self.obj)
        front, side = xyz[xyz[:, 0] < 1], xyz[xyz[:, 0] >= 1]
        self.assertGreater(min(len(front), len(side)), 100)
        np.testing.assert_allclose(front[:, 2], -1.2, atol=.01)
        np.testing.assert_allclose(side[:, 0], 1.5, atol=.01)
        path = camera_path(self.scan, additional=(moving, matrix))
        self.assertEqual(path["split"], 3)
        self.assertEqual(len(path["poses"]), 6)
        np.testing.assert_allclose(path["poses"][3], (transform[:3] @ np.vstack([pose, [0,0,0,1]])).ravel())
        self.assertEqual(originals, [p.read_bytes() for p in (self.scan, moving)])

        # C looks left in A. Chaining it through B would put this wall in front.
        third = self.scan.with_name("third.room")
        third.write_bytes(originals[1])
        left = third.with_suffix(".txt")
        turn = transform.copy()
        turn[:3, :3] = transform[:3, :3].T
        turn[0, 3] = -.1
        np.savetxt(left, turn)
        self.obj.unlink()
        result = self.run_tool(*args, "--add-scan", third, left)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"9 views,", result.stdout)
        xyz, _, _ = read_obj(self.obj)
        self.assertGreater((xyz[:, 0] < -1).sum(), 100)
        np.testing.assert_allclose(xyz[xyz[:, 0] < -1, 0], -1.5, atol=.01)
        path = camera_path(self.scan, additional=[(moving, matrix), (third, left)])
        self.assertEqual(path["starts"], [0, 3, 6])
        self.assertEqual(len(path["poses"]), 9)
        np.testing.assert_allclose(path["poses"][6], (turn[:3] @ np.vstack([pose, [0,0,0,1]])).ravel())
        self.obj.unlink()
        self.assertIn(b"different room", self.run_tool(*args, "--add-scan", moving, left).stderr)
        self.assertFalse(self.obj.exists())
        result = self.run_tool(*args, "--min-depth-cm", "50", "--moving-min-depth-cm", "130")
        self.assertIn(b"no usable depth", result.stderr)
        self.assertFalse(self.obj.exists())
        self.assertNotEqual(self.run_tool(*args, "--moving-min-depth-cm", "401").returncode, 0)
        self.assertNotEqual(self.run_tool(ROOM, self.scan, self.obj, "--moving-min-depth-cm", "100").returncode, 0)
        moving.write_bytes(originals[1][:44 + 2*(104 + 80*60*2)])
        self.assertIn(b"three accepted views", self.run_tool(*args).stderr)
        moving.write_bytes(originals[1][:12] + struct.pack("<d", 71) + originals[1][20:])
        self.assertIn(b"calibration", self.run_tool(*args).stderr)
        for bad in (np.diag([-1, 1, 1, 1]), np.diag([1, 1, 1, 2]), np.eye(3)):
            np.savetxt(matrix, bad)
            self.assertNotEqual(self.run_tool(*args).returncode, 0)
        self.assertFalse(self.obj.exists())

    def test_pivot_keeps_rotation_and_ignores_position(self):
        right = np.array([[0, 0, 1, .4], [0, 1, 0, .25], [-1, 0, 0, 0]])
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 80, 60, 70, 70, 39.5, 29.5))
            for seq, pose in enumerate([np.eye(3, 4)]*4 + [right]*4):
                f.write(struct.pack("<Q12d", seq, *pose.ravel()))
                f.write(np.full((60, 80), 1200, dtype="<u2").tobytes())
        original = self.scan.read_bytes()
        result = self.run_tool(ROOM, self.scan, self.obj, "--preserve-near", "--pivot")
        self.assertEqual(result.returncode, 0, result.stderr)
        xyz, _, _ = read_obj(self.obj)
        side = xyz[xyz[:, 0] > .9]
        self.assertGreater(len(side), 100)
        np.testing.assert_allclose(side[:, 0], 1.2, atol=.01)
        self.assertAlmostEqual(side[:, 1].mean(), 0., delta=.03)
        self.assertTrue((xyz[:, 2] < -1.1).any())
        self.assertEqual(camera_path(self.scan)["poses"][-1], right.ravel().tolist())
        right[:, 3] = 0
        self.assertEqual(camera_path(self.scan, True)["poses"][-1], right.ravel().tolist())
        html = self.scan.with_suffix(".html")
        export(self.obj, html, room=True, scan=self.scan, pivot=True)
        page = html.read_text(encoding="utf-8")
        self.assertIn('"pivot":true', page)
        self.assertIn("function setupCamera", page)
        self.assertNotIn("@PATH@", page)
        self.assertEqual(self.scan.read_bytes(), original)
        self.scan.write_bytes(original[:-1])
        with self.assertRaises(ValueError):
            camera_path(self.scan)

    def test_panorama_aligns_rotations_and_keeps_depth_edges(self):
        # Three different headings see two planes. The fourth view is an outlier.
        y, x = np.indices((80, 120))
        rays = np.stack([(x-59.5)/100, (39.5-y)/100, np.ones_like(x)], axis=-1)
        with self.scan.open("wb") as f:
            f.write(struct.pack("<4sii4d", b"ATR1", 120, 80, 100, 100, 59.5, 39.5))
            for seq, angle in enumerate(np.radians([-6, 0, 6, 0])):
                c, s = np.cos(angle), np.sin(angle)
                pose = np.array([[c, 0, s, .1*seq], [0, 1, 0, 0], [-s, 0, c, 0]])
                world = rays @ pose[:, :3].T
                depth = np.where(world[..., 0] < 0, 1000, 1800) / world[..., 2]
                depth[world[..., 1] > .18] = 0
                if seq == 3:
                    depth.fill(500)
                f.write(struct.pack("<Q12d", seq, *pose.ravel()))
                f.write(depth.round().astype("<u2").tobytes())
        for flags in [[], ["--pivot", "--fine"], ["--pivot", "--preserve-near"]]:
            result = self.run_tool(ROOM, self.scan, self.obj, "--panorama", *flags)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(self.obj.exists())
        result = self.run_tool(ROOM, self.scan, self.obj, "--panorama", "--pivot")
        if b"Rebuild atlas_room with OpenCV" in result.stderr:
            self.skipTest("Panorama requires OpenCV")
        self.assertEqual(result.returncode, 0, result.stderr)
        xyz, _, faces = read_obj(self.obj)
        for left, distance in [(True, 1.), (False, 1.8)]:
            plane = xyz[xyz[:, 0] < -.05] if left else xyz[xyz[:, 0] > .05]
            self.assertGreater(len(plane), 100)
            np.testing.assert_allclose(plane[:, 2], -distance, atol=.025)
        self.assertLess(np.ptp(xyz[faces, 2], axis=1).max(), .1)
        self.assertLess(np.max(xyz[:, 1]/-xyz[:, 2]), .20)

    def test_tracker_capture(self):
        clip = self.scan.with_suffix(".atlas")
        with clip.open("wb") as f:
            f.write(b"ATLAS01\0")
            for seq in range(18):
                f.write(struct.pack("<cQii4d", b"F", seq, 80, 60, 70, 70, 39.5, 29.5))
                # A side wall and floor give the tracker three independent normals.
                y, x = np.indices((60, 80))
                z = np.minimum(1.234, 70 * .35 / np.maximum(39.5 - x, 1))
                z = np.minimum(z, 70 * .30 / np.maximum(y - 29.5, 1))
                if seq == 0:
                    z.fill(0)  # The rejected frame must never reach the file.
                f.write(z.astype("<f8").tobytes())
            f.write(b"E")
        result = self.run_tool(TRACK, "--room", self.scan, "--stationary-replay", clip)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = self.scan.read_bytes()
        self.assertEqual(data[:4], b"ATR1")
        self.assertEqual(struct.unpack_from("<Q", data, 44)[0], 1)
        self.assertEqual(len(data), 44 + 10 * (104 + 80*60*2))
        self.assertEqual(struct.unpack_from("<H", data, 44 + 104 + 2*70)[0], 1234)
        self.assertNotEqual(self.run_tool(TRACK, "--room", self.scan, clip).returncode, 0)
        self.assertEqual(self.scan.read_bytes(), data)
        self.scan.write_bytes(data[:-1])
        self.assertNotEqual(self.run_tool(ROOM, self.scan, self.obj).returncode, 0)
        self.assertFalse(self.obj.exists())
