"""Run python live_map.py for OAK capture or pass a .atlas recording or saved .ply map."""
import argparse
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import subprocess
from tempfile import SpooledTemporaryFile
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QSlider, QComboBox, QCheckBox)

from live_view import ACCEPTED, STATES, Scene, DisplayFrame, read_frames
from map_layers import height_colors, load_snapshot, neighbor_counts, select_points

TRACKER = Path(__file__).parent / "build/live/Release/atlas_track.exe"


class TrackingLog:
    """Store each tracker packet before the viewer drops superseded updates."""

    def __init__(self):
        # Spill long sessions to a temporary file. Never retain point clouds.
        self.buffer = SpooledTemporaryFile(max_size=1024 * 1024, mode="w+", newline="", encoding="utf-8")
        self.lock = Lock()
        self.writer = csv.writer(self.buffer)
        self.writer.writerow(["frame", "elapsed_s", "status", "accepted", "voxels",
                              "x_m", "y_m", "z_m", "r00", "r01", "r02", "r10",
                              "r11", "r12", "r20", "r21", "r22"])

    def record(self, frame, elapsed, voxels):
        # Times are host arrival times. Rejected frames carry the last trusted pose.
        accepted = int(STATES.index(frame.status) in ACCEPTED)
        with self.lock:
            self.writer.writerow([frame.sequence, elapsed, frame.status, accepted, voxels,
                                  *frame.pose[:, 3], *frame.pose[:, :3].ravel()])

    def save(self, path, through_frame):
        # The tracker may have advanced beyond the frame on screen at click time.
        with self.lock, Path(path).open("x", newline="", encoding="utf-8") as out:
            self.buffer.seek(0)
            try:
                for line in self.buffer:
                    out.write(line)
                    if line.startswith(f"{through_frame},"):
                        break
            finally:
                self.buffer.seek(0, os.SEEK_END)


def read_diagnostics(pipe, messages, status):
    # Keep calibration messages separate from binary map packets.
    for raw in pipe:
        line = raw.decode(errors="replace").strip()
        if line.startswith("ATLAS_STATUS "):
            if status is not None:
                status.append(line.removeprefix("ATLAS_STATUS "))
        elif line:
            messages.append(line)


def stream_map(recording, stop, updates, max_depth=None, min_frames=1, subpixel=None, status=None, icp_cm=4, confirm_window=None, history=None, room=None):
    command = [TRACKER, "--live", "--viewer"]
    if room:
        command.extend(["--room", room])
    if icp_cm != 4:
        command.extend(["--icp-voxel", str(icp_cm / 100)])
    if subpixel is not None:
        if recording or subpixel not in ("off", "3"):
            raise ValueError("Subpixel mode requires live OAK capture and off or 3")
        command.extend(["--subpixel", subpixel])
    if max_depth is not None:
        command.extend(["--max-depth", str(max_depth)])
    if confirm_window is not None:
        command.extend(["--confirm-window", str(confirm_window)])
    if min_frames != 1:
        command.extend(["--min-frames", str(min_frames)])
    if recording:
        command.append(recording)
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENCV_LOG_LEVEL="ERROR", DEPTHAI_LEVEL="error")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as proc:
        messages = deque(maxlen=12)
        diagnostics = Thread(target=read_diagnostics, args=(proc.stderr, messages, status))
        diagnostics.start()
        try:
            cloud = np.empty((0, 3))
            start = None
            fps = 0.
            for index, frame in enumerate(read_frames(proc.stdout, allow_empty_map=max_depth is not None or min_frames > 1)):
                if stop.is_set():
                    return
                if len(frame.cloud):
                    cloud = frame.cloud
                now = monotonic()
                if start is None:
                    start = now
                elif now > start:
                    fps = index / (now - start)
                if history is not None:
                    history.record(frame, now - start, len(cloud))
                # Carry the last trusted map through rejected poses.
                updates.append((frame._replace(cloud=cloud), fps))
            if proc.wait():
                diagnostics.join()
                raise RuntimeError("\n".join(messages) or f"Tracker exited with code {proc.returncode}")
        finally:
            # Broken pipe makes the tracker exit and join its camera thread.
            proc.stdout.close()
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
            diagnostics.join()


def save_snapshot(cloud, path):
    with Path(path).open("xb") as out:
        out.write(("ply\nformat binary_little_endian 1.0\n"
                   f"element vertex {len(cloud)}\nproperty double x\n"
                   "property double y\nproperty double z\nend_header\n").encode("ascii"))
        out.write(cloud.astype("<f8", copy=False).tobytes())


class MapScene(Scene):
    """Cache the filtered XYZ data across mouse moves and redraws."""
    def __init__(self):
        super().__init__()
        self.points = np.empty((0, 3))
        self.colors = None

    def draw_clouds(self, pen, visible, matrix, origin):
        if not len(self.points):
            return
        width, height = self.width(), self.height()
        xy = np.rint(self.points @ matrix + origin).astype(np.int32)
        x, y = xy.T
        inside = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
        indices = np.flatnonzero(inside)
        pixels = np.zeros((height, width), dtype=np.uint32)
        if self.colors is not None:
            # Sort once, then use a depth buffer to keep the nearest 2x2 point.
            depth = self.points @ np.cross(matrix[:, 0], matrix[:, 1])
            indices = indices[np.argsort(depth[indices])]
            rank = np.arange(1, len(indices) + 1, dtype=np.uint32)
        else:
            rank = 0xff65efdc
        x, y = x[indices], y[indices]
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            np.maximum.at(pixels, (y + dy, x + dx), rank)
        if self.colors is not None:
            pixels = np.r_[np.uint32(0), self.colors[indices]][pixels]
        pen.drawImage(0, 0, QImage(pixels.data, width, height, width * 4, QImage.Format_ARGB32))


class LiveMap(QWidget):
    def __init__(self, recording=None, max_depth=None, min_frames=1, subpixel=None, icp_cm=4, confirm_window=None, room=None):
        super().__init__()
        self.snapshot = bool(recording and Path(recording).suffix.lower() == ".ply")
        self.setWindowTitle("ATLAS  /  " + (Path(recording).name if self.snapshot else "Live mapping"))
        if room:
            self.setWindowTitle("ATLAS  /  Recording room  /  Esc to build mesh")
        self.cloud = np.empty((0, 3))
        self.neighbors = None
        self.resize(1120, 760)
        self.setStyleSheet("""
            QWidget {background:#101f30;color:#dae9f5;font:14px 'Segoe UI'}
            QComboBox {background:#203750;padding:5px 8px;border:1px solid #36526b;border-radius:4px}
            QPushButton {background:#203750;border-radius:5px;padding:7px 14px}
            QPushButton:hover {background:#36526b}
            #save:enabled {background:#65efdc;color:#08121e}
            #save:disabled {color:#8596ac}
            #brand {color:#65efdc;font:bold 17px 'Segoe UI';letter-spacing:3px}
            #stats {font:14px Consolas}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        header = QHBoxLayout()
        layout.addLayout(header)
        brand = QLabel("ATLAS")
        brand.setObjectName("brand")
        header.addWidget(brand)
        source = "Map replay" if recording else f"OAK keyframes   |   3-axis gyro   |   Subpixel {subpixel or '3'}"
        if max_depth is not None:
            source += f"   |   Depth up to {max_depth:g} m"
        if min_frames > 1:
            source += f"   |   {min_frames}/{confirm_window} frames" if confirm_window else f"   |   {min_frames}+ frames"
        title = "Saved map" if self.snapshot else f"{source}    ·    {icp_cm} cm ICP"
        header.addWidget(QLabel(f"   /   {title}    ·    5 cm map"))
        header.addStretch()
        self.scene = MapScene()
        self.scene.show_camera = not self.snapshot
        for label, top in [("Top view", True), ("Reset view", False)]:
            button = QPushButton(label)
            button.clicked.connect(lambda _, t=top: self.scene.reset(t))
            header.addWidget(button)
        self.save = QPushButton("Save PLY + CSV")
        self.save.setToolTip("Save the full map and tracking history through this frame")
        self.save.setObjectName("save")
        self.save.setEnabled(False)
        self.save.clicked.connect(self.save_map)
        header.addWidget(self.save)
        self.save.setVisible(not self.snapshot)
        tools = QHBoxLayout()
        layout.addLayout(tools)
        self.color = QCheckBox("Height color")
        self.color.setChecked(True)
        tools.addWidget(self.color)
        self.legend = QLabel('<span style="color:#749cff">Low</span> · '
                             '<span style="color:#46e8c4">Y = 0</span> · '
                             '<span style="color:#ff9073">High</span>')
        tools.addWidget(self.legend)
        tools.addSpacing(12)
        self.slice = QComboBox()
        for label, value in [("All heights", None), ("5 cm slice", .05),
                             ("20 cm slice", .2), ("50 cm slice", .5)]:
            self.slice.addItem(label, value)
        tools.addWidget(self.slice)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(-250, 250)
        self.slider.setToolTip("Slice center relative to the starting camera height")
        self.slider.setSingleStep(5)
        self.slider.setEnabled(False)
        tools.addWidget(self.slider, 1)
        self.height_label = QLabel("Y +0.00 m")
        tools.addWidget(self.height_label)
        tools.addSpacing(10)
        self.filter = QComboBox()
        for label, count in [("All points", 0), ("3+ neighbors", 3), ("6+ neighbors", 6), ("8+ neighbors", 8)]:
            self.filter.addItem(label, count)
        self.filter.setToolTip("Show voxels with this many occupied neighbors in the surrounding 26 cells.")
        tools.addWidget(self.filter)
        self.visible_count = QLabel()
        tools.addWidget(self.visible_count)
        self.slider.valueChanged.connect(self.refresh)
        self.slice.currentIndexChanged.connect(self.refresh)
        self.filter.currentIndexChanged.connect(self.refresh)
        self.color.toggled.connect(self.refresh)
        layout.addWidget(self.scene, 1)
        self.stats = QLabel("Loading recording…" if recording else "Keep the camera supported and still while ATLAS connects and calibrates…")
        self.stats.setTextFormat(Qt.PlainText)
        self.stats.setObjectName("stats")
        self.stats.setWordWrap(True)
        layout.addWidget(self.stats)
        self.hint = QLabel("Drag to orbit   ·   Right-drag to pan   ·   Scroll to zoom   ·   Grid 1 m   ·   Esc to close")
        self.hint.setTextFormat(Qt.PlainText)
        layout.addWidget(self.hint)

        self.stop = Event()
        self.updates = deque(maxlen=1)
        self.status = deque(maxlen=1)
        self.timer = QTimer(self)
        self.worker = None
        if self.snapshot:
            points = load_snapshot(recording)
            self.scene.frames = [DisplayFrame(0, np.eye(3, 4), points, "Saved map")]
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            self.scene.focus_xy = center[:2]
            self.scene.focus_depth = center[2]
            self.slider.setRange(int(np.floor(points[:, 1].min() * 100)), int(np.ceil(points[:, 1].max() * 100)))
            self.set_cloud(points)
            self.stats.setText(f"{len(points):,} stored voxels    |    Height relative to the first camera pose    |    View changes leave the original file intact")
            return
        self.history = TrackingLog()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.task = self.worker.submit(stream_map, recording, self.stop, self.updates, max_depth, min_frames, subpixel, self.status, icp_cm, confirm_window, self.history, room)
        self.timer.timeout.connect(self.advance)
        self.timer.start(16)

    def set_cloud(self, cloud):
        if self.cloud is cloud:
            return
        self.cloud = cloud
        self.neighbors = None
        self.refresh()

    def refresh(self):
        center = self.slider.value() / 100
        thickness = self.slice.currentData()
        self.slider.setEnabled(thickness is not None)
        self.height_label.setText(f"Y {center:+.2f} m" if thickness else "All levels")
        minimum = self.filter.currentData()
        if minimum and self.neighbors is None:
            self.neighbors = neighbor_counts(self.cloud)
        points = select_points(self.cloud, self.neighbors, minimum, center, thickness)
        self.scene.points = points
        self.legend.setVisible(self.color.isChecked())
        self.scene.colors = height_colors(points[:, 1]) if self.color.isChecked() else None
        self.visible_count.setText(f"{len(points):,} visible")
        self.scene.update()

    def advance(self):
        # Read completion first so a final packet cannot be missed at EOF.
        done = self.task.done()
        if self.status and not self.scene.frames:
            self.stats.setText(self.status.popleft())
        if self.updates:
            frame, fps = self.updates.popleft()
            frames = self.scene.frames
            if frames:
                # Poses are views into large packets. Keep only the path and latest map.
                old = frames[-1]
                frames[-1] = old._replace(pose=old.pose.copy(), cloud=np.empty((0, 3)))
            frames.append(frame)
            del frames[:-300]
            self.scene.index = len(frames) - 1
            self.set_cloud(frame.cloud)
            self.scene.update()
            self.save.setEnabled(bool(len(frame.cloud)))
            x, y, z = frame.pose[:, 3]
            self.stats.setText(f"Frame {frame.sequence}   {frame.status}   {len(frame.cloud):,} voxels"
                               f"   X {x:+.2f}   Y {y:+.2f}   Z {z:+.2f} m   {fps:.1f} updates/s")
        if done:
            self.timer.stop()
            try:
                self.task.result()
            except Exception as error:
                self.stats.setText(f"Mapping stopped. {error}")
            else:
                self.stats.setText(self.stats.text() + "   ·   Finished")

    def save_map(self):
        path = Path("recordings") / datetime.now().strftime("map_%Y%m%d_%H%M%S_%f.ply")
        frame = self.scene.frames[-1]
        try:
            path.parent.mkdir(exist_ok=True)
            save_snapshot(frame.cloud, path)
        except OSError as error:
            self.hint.setText(f"Save failed. {error}")
            return
        try:
            self.history.save(path.with_suffix(".csv"), frame.sequence)
            self.hint.setText(f"Saved {path} and matching tracking CSV")
        except OSError as error:
            self.hint.setText(f"Saved {path}. CSV failed. {error}")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        self.stop.set()
        if self.worker is not None:
            self.worker.shutdown(wait=False)
            # Wait for the final writer via a callback without blocking the UI.
            self.task.add_done_callback(lambda _, log=self.history: log.buffer.close())
        super().closeEvent(event)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?")
    parser.add_argument("--room", type=Path, help="Save accepted views for offline mesh reconstruction")
    parser.add_argument("--max-depth", type=float, help="Maximum forward depth added to the map in meters")
    parser.add_argument("--confirm-window", type=int, help="Require confirmations within this many accepted frames (1-64)")
    parser.add_argument("--min-frames", type=int, default=1, help="Distinct accepted frames required per voxel")
    parser.add_argument("--subpixel", choices=("off", "3"), help="Live OAK disparity precision in fractional bits")
    parser.add_argument("--icp-cm", type=int, choices=(4, 6), default=4,
                        help="Tracking voxel size in cm. The map stays at 5 cm.")
    args = parser.parse_args()
    snapshot = args.recording and Path(args.recording).suffix.lower() == ".ply"
    if args.room and (snapshot or args.room.exists() or args.room.suffix != ".room"):
        parser.error("--room needs a new .room path and a depth source")
    if snapshot and (args.max_depth is not None or args.min_frames != 1 or args.icp_cm != 4 or args.confirm_window is not None):
        parser.error("Capture and tracker settings do not apply to saved PLY maps.")
    if args.recording and args.subpixel is not None:
        parser.error("--subpixel only applies to live OAK capture")
    if args.confirm_window is not None and not args.min_frames <= args.confirm_window <= 64:
        parser.error("--confirm-window must be at least --min-frames and at most 64")
    if not 1 <= args.min_frames <= 2147483647:
        parser.error("--min-frames must be a positive 32-bit integer")
    if args.max_depth is not None and (not np.isfinite(args.max_depth) or args.max_depth <= 0):
        parser.error("--max-depth must be finite and positive")
    if not snapshot and not TRACKER.exists():
        parser.error("Build atlas_track in build/live with Open3D and DepthAI enabled in Release.")
    app = QApplication([])
    try:
        viewer = LiveMap(args.recording, args.max_depth, args.min_frames, args.subpixel, args.icp_cm, args.confirm_window, args.room)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    viewer.show()
    status = app.exec()
    if args.room:
        # Join capture before the parent starts reading the depth file.
        viewer.task.result()
    raise SystemExit(status)
