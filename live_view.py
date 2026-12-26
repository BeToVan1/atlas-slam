"""python live_view.py [recordings/walk.atlas]  (Python 3.10+, NumPy, SciPy, PyQt5)"""
import argparse
import os
import struct
from tempfile import TemporaryDirectory
from typing import NamedTuple
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from PyQt5.QtCore import Qt, QTimer, QPointF
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygon
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QSlider)
from tracking import mapped_frames


TRACKER = Path(__file__).parent / "build/geometry/Release/atlas_track.exe"
HEADER = struct.Struct("=4sQIB")  # magic, sequence, point count, tracking state


STATES = ("Tracking", "Motion assisted", "Uncertain", "Lost", "Recovered",
          "Lost - restart required", "Waiting for valid depth")
ACCEPTED = {0, 1, 4}


class DisplayFrame(NamedTuple):
    sequence: int
    pose: np.ndarray  # 3 x 4 camera-to-world matrix
    cloud: np.ndarray
    status: str


def read_frames(pipe, *, allow_empty_map=False):
    while header := pipe.read(HEADER.size):
        if len(header) != HEADER.size:
            raise ValueError("Incomplete pose header")
        magic, sequence, count, state = HEADER.unpack(header)
        if (magic != b"ATV2" or count > 16 * 1024 * 1024 or state >= len(STATES)
                or (count and state not in ACCEPTED)
                or (not count and state in ACCEPTED and not allow_empty_map)):
            raise ValueError("Invalid viewer packet")
        size = (12 + 3 * count) * 8
        packet = pipe.read(size)
        if len(packet) != size:
            raise ValueError("Incomplete pose or cloud")
        values = np.frombuffer(packet, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite viewer data")
        yield DisplayFrame(sequence, values[:12].reshape(3, 4), values[12:].reshape(-1, 3),
                           STATES[state])


def spatial_frames(recording=None, export=None, voxel=0.10):
    command = [TRACKER, "--viewer"]
    if export:
        command.extend(["--export", export, "--voxel", str(voxel)])
    if recording:
        command.append(recording)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=dict(os.environ, OMP_NUM_THREADS="4")) as proc:
        try:
            yield from read_frames(proc.stdout)
            if proc.wait():
                raise ValueError(proc.stderr.read().decode(errors="replace").strip())
        finally:
            if proc.poll() is None:
                proc.terminate()


def display_frames(recording, planar, demo, tum, export=None, voxel=0.10):
    if tum or demo:
        from tum_walk import inputs, write_clip
        with TemporaryDirectory() as folder:
            clip = Path(folder) / "kinect.atlas"
            files = inputs(False)[1]
            write_clip(files[:24] if demo else files, clip, blocked=(8, 9) if demo else ())
            yield from display_frames(clip, planar, False, False, export, voxel)
    elif planar:
        source = scans(recording)
        try:
            for seq, (x, z, yaw), cloud, status in mapped_frames(source):
                rotation = Rotation.from_euler("y", yaw).as_matrix()
                yield DisplayFrame(seq, np.column_stack((rotation, [x, 0, z])), cloud, status)
        finally:
            source.close()
    else:
        yield from spatial_frames(recording, export, voxel)


def read_points(pipe):
    # Local C++ stream uses native byte order. One sequence and 64 x 48 XYZ triples.
    size = 8 + 64 * 48 * 3 * 8
    while packet := pipe.read(size):
        if len(packet) != size:
            raise ValueError("Incomplete point cloud from ATLAS")
        sequence = int.from_bytes(packet[:8], sys.byteorder)
        yield sequence, np.frombuffer(packet, dtype=np.float64, offset=8).reshape(-1, 3)


def scans(recording=None, *, exe=Path(__file__).parent / "build/Debug/atlas.exe"):
    command = [str(exe), "--points-binary"]
    if recording:
        command.append(recording)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            yield from read_points(proc.stdout)
            if proc.wait():
                raise ValueError(proc.stderr.read().decode(errors="replace").strip())
        finally:
            if proc.poll() is None:
                proc.terminate()


class Scene(QWidget):
    def __init__(self, kinect=False):
        super().__init__()
        self.kinect = kinect
        self.show_camera = True
        self.focus_xy = (0, 0)
        self.focus_depth = 2.7 if kinect else 1.25
        self.frames = []
        self.index = 0
        self.solo = False
        self.setMinimumSize(640, 360)
        self.reset()

    def reset(self, top=False):
        self.angle, self.tilt = (0, np.pi/2) if top else (-.52, .83)
        if self.kinect and not top:
            self.angle, self.tilt = -.36, .55
        self.zoom = 1
        self.pan = QPointF()
        self.update()

    def mousePressEvent(self, event):
        self.anchor = event.pos()

    def mouseMoveEvent(self, event):
        delta = event.pos() - self.anchor
        self.anchor = event.pos()
        if event.buttons() & Qt.RightButton:
            self.pan += QPointF(delta)
        else:
            self.angle += delta.x() * .009
            self.tilt = np.clip(self.tilt + delta.y() * .009, -1.55, np.pi/2)
        self.update()

    def wheelEvent(self, event):
        self.zoom = np.clip(self.zoom * 1.15**(event.angleDelta().y()/120), .3, 6)
        self.update()

    def paintEvent(self, event):
        pen = QPainter(self)
        pen.fillRect(self.rect(), QColor("#08121e"))
        if not self.frames:
            return
        width, height = self.width(), self.height()
        scale = min(width / 9, height / 7.6) * self.zoom
        a, b = np.cos(self.angle), np.sin(self.angle)
        c, d = np.cos(self.tilt), np.sin(self.tilt)
        # Orthographic view. Center the simulated room relative to the first pose.
        matrix = scale * np.array([[a, b*d], [0, -c], [b, -a*d]])
        origin = [width/2 + self.pan.x(), height/2 + self.pan.y()] - np.array([*self.focus_xy, self.focus_depth]) @ matrix

        def project(x, y, z):
            return QPointF(*([x, y, z] @ matrix + origin))

        pen.setPen(QColor("#203348"))
        for i in range(-4, 5):
            pen.drawLine(project(i, -1.35, -3), project(i, -1.35, 5))
            pen.drawLine(project(-4, -1.35, i+1), project(4, -1.35, i+1))

        visible = self.frames[:self.index+1]
        self.draw_clouds(pen, visible, matrix, origin)
        if not self.show_camera:
            return
        pen.setRenderHint(QPainter.Antialiasing)
        path = [project(*frame.pose[:, 3]) for frame in visible]
        pen.setPen(QPen(QColor("#ffb55c"), 3))
        for start, end in zip(path, path[1:]):
            pen.drawLine(start, end)
        pose = visible[-1].pose
        center = pose[:, 3]
        # Camera axes are the columns of its rotation. The short up marker shows roll.
        tip = center + .55 * pose[:, 2]
        pen.drawLine(path[-1], project(*tip))
        pen.setPen(QPen(QColor("#ffb55c"), 1.5))
        corners = [project(*(tip + x*pose[:, 0] + y*pose[:, 1]))
                   for x, y in [(-.23,.15), (.23,.15), (.23,-.15), (-.23,-.15)]]
        for i, point in enumerate(corners):
            pen.drawLine(point, corners[i-1])
            pen.drawLine(point, path[-1])
        pen.drawLine(project(*tip), project(*(tip + .25*pose[:, 1])))
        pen.setBrush(QColor("#08121e"))
        pen.drawEllipse(path[-1], 6, 6)

    def draw_clouds(self, pen, visible, matrix, origin):
        for i, (_, _, cloud, _) in enumerate(visible):
            if not len(cloud):
                continue
            latest = i == self.index
            if self.solo and not latest:
                continue
            xy = np.rint(cloud @ matrix + origin).astype(np.int32)
            # Fade the floor and ceiling so interior surfaces remain visible.
            interior = np.abs(cloud[:, 1]) < 1.32
            for mask, color, size in [(~interior, "#7435516c", 1), (interior, "#995785ac", 2)]:
                points = QPolygon()
                points.setPoints(xy[mask].ravel().tolist())
                pen.setPen(QPen(QColor("#65efdc" if latest else color), size))
                pen.drawPoints(points)


class Viewer(QWidget):
    def __init__(self, recording=None, demo=False, *, planar=False, tum=False, export=None, voxel=0.10):
        super().__init__()
        self.setWindowTitle("ATLAS   /   3D room survey")
        self.resize(1120, 790)
        self.setStyleSheet("""
            QWidget {background:#101f30;color:#dae9f5;font:14px 'Segoe UI'}
            QPushButton {background:#203750;border-radius:5px;padding:7px 14px}
            QPushButton:hover {background:#36526b}
            QPushButton:checked, #play {background:#65efdc;color:#08121e}
            #brand {color:#65efdc;font:bold 17px 'Segoe UI';letter-spacing:3px}
            #stats {font:14px Consolas;color:#d2e0ef}
            QSlider::groove:horizontal {height:4px;background:#3d526a}
            QSlider::handle:horizontal {background:#65efdc;width:14px;margin:-5px 0;border-radius:7px}
        """)
        planar = planar or not TRACKER.exists()
        if planar and export:
            raise ValueError("PLY export requires the C++ tracker")
        self.export = export
        self.snapshot_index = None
        self.stream = display_frames(recording, planar, demo, tum, export, voxel)
        # Only this worker advances the generators. Qt owns the scene and widgets.
        self.tracker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ICP")
        self.pending = self.tracker.submit(next, self.stream, None)
        self.done = False
        self.scene = Scene(kinect=tum or demo)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        header = QHBoxLayout()
        layout.addLayout(header)
        brand = QLabel("ATLAS")
        brand.setObjectName("brand")
        header.addWidget(brand)
        name = Path(recording).name if recording else "Room simulator"
        if demo:
            name = "Kinect · simulated loss at 8–9"
        if tum:
            name = "Kinect · Freiburg 2 XYZ"
        method = "Python 3-DoF" if planar else "C++ 6-DoF"
        header.addWidget(QLabel(f"   /   {name}    ·    {method} ICP"))
        header.addStretch()
        solo = QPushButton("Current scan only")
        solo.setCheckable(True)
        solo.toggled.connect(self.toggle_scan)
        if not export:
            header.addWidget(solo)
        for label, top in [("Top view", True), ("Reset view", False)]:
            button = QPushButton(label)
            button.clicked.connect(lambda _, t=top: self.scene.reset(t))
            header.addWidget(button)
        layout.addWidget(self.scene, 1)
        self.stats = QLabel()
        self.stats.setObjectName("stats")
        layout.addWidget(self.stats)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.play = QPushButton("Pause")
        self.play.setObjectName("play")
        self.play.clicked.connect(self.toggle_play)
        controls.addWidget(self.play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(not export)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.select)
        controls.addWidget(self.slider, 1)
        layer = "Voxel map" if export else "Latest scan"
        controls.addWidget(QLabel(f"  <font color='#65efdc'>● {layer}</font>   "
                                   "<font color='#ffb55c'>━ Camera path</font>"))
        mode = f"Exporting {voxel:g} m voxels to {export}" if export else "Scrub captured frames"
        self.hint = QLabel("Drag to orbit   \u00b7   Right-drag to pan   \u00b7   Scroll to zoom   \u00b7   "
                           f"Grid spacing 1 m   \u00b7   {mode}")
        self.hint.setTextFormat(Qt.PlainText)
        layout.addWidget(self.hint)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(250)

    def toggle_scan(self, checked):
        self.scene.solo = checked
        self.select(self.scene.index)

    def select(self, index):
        if not self.scene.frames:
            return
        self.scene.index = index
        seq, pose, cloud, status = self.scene.frames[index]
        x, y, z = pose[:, 3]
        yaw, neg_pitch, roll = Rotation.from_matrix(pose[:, :3]).as_euler("YXZ", degrees=True)
        count = len(cloud) if self.scene.solo else sum(len(f.cloud) for f in self.scene.frames[:index+1])
        if not len(cloud) and not status.startswith("Waiting"):
            status += " (pose held)"
        color = "#ffb55c" if not len(cloud) else "#65efdc" if status == "Recovered" else "#d2e0ef"
        self.stats.setStyleSheet(f"color: {color}")
        self.stats.setText(f"Frame {seq:02}   {status}   {count:,} points     "
                           f"X {x:+.2f}   Y {y:+.2f}   Z {z:+.2f} m     "
                           f"Yaw {yaw:+.1f}°   Pitch {-neg_pitch:+.1f}°   Roll {roll:+.1f}°")
        self.scene.update()

    def pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.done and self.slider.value() == self.slider.maximum():
            self.slider.setValue(0)
        self.timer.start()
        self.play.setText("Pause")

    def advance(self):
        if self.scene.index < len(self.scene.frames)-1:
            self.slider.setValue(self.scene.index+1)
            return
        if self.done or not self.pending.done():
            return  # Let Qt keep servicing mouse events while ICP works.
        try:
            frame = self.pending.result()
        except Exception as error:
            self.pause()
            self.play.setEnabled(False)
            if self.export:
                self.hint.setText("Export stopped")
            self.stats.setText("Tracking stopped: " + str(error))
            self.tracker.submit(self.stream.close)
            return
        if frame is None:
            self.done = True
            self.pause()
            if self.export:
                self.play.setText("Saved")
                self.play.setEnabled(False)
                self.hint.setText(f"Saved {self.export}   |   Drag to orbit, right-drag to pan, scroll to zoom")
            else:
                self.play.setText("Replay")
            if not self.scene.frames:
                self.stats.setText("No frames in recording.")
                self.play.setEnabled(False)
            return
        if self.export and len(frame.cloud):
            # A rejected frame has no replacement map. Keep the last accepted one.
            if self.snapshot_index is not None:
                old = self.scene.frames[self.snapshot_index]
                # The pose is a view into the same packet as the entire cloud.
                self.scene.frames[self.snapshot_index] = old._replace(
                    pose=old.pose.copy(), cloud=np.empty((0, 3)))
            self.snapshot_index = len(self.scene.frames)
        self.scene.frames.append(frame)
        self.pending = self.tracker.submit(next, self.stream, None)
        index = len(self.scene.frames)-1
        self.slider.setMaximum(index)
        self.slider.setValue(index)
        if index == 0:
            self.select(0)

    def closeEvent(self, event):
        self.pause()
        # Queue cleanup after any in-flight next(). Closing a running generator is unsafe.
        self.tracker.submit(self.stream.close)
        self.tracker.shutdown(wait=False)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("recording", nargs="?")
    source.add_argument("--demo-loss", action="store_true", help="Use cached TUM fr2/xyz with two blank frames")
    source.add_argument("--tum", action="store_true", help="Replay the cached TUM fr2/xyz sequence")
    parser.add_argument("--planar", action="store_true", help="Use the original Python tracker")
    args = parser.parse_args()
    viewer = Viewer(args.recording, args.demo_loss, planar=args.planar, tum=args.tum)
    viewer.show()
    sys.exit(app.exec())
