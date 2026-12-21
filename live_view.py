"""python live_view.py [recordings/walk.atlas]  (Python 3.10+, NumPy, SciPy, PyQt5)"""
import argparse
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QTimer, QPointF
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygon
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QSlider)
from tracking import mapped_frames


def read_points(pipe):
    # Local C++ stream uses native byte order. One sequence and 64 x 48 XYZ triples.
    size = 8 + 64 * 48 * 3 * 8
    while packet := pipe.read(size):
        if len(packet) != size:
            raise ValueError("Incomplete point cloud from ATLAS")
        sequence = int.from_bytes(packet[:8], sys.byteorder)
        yield sequence, np.frombuffer(packet, dtype=np.float64, offset=8).reshape(-1, 3)


def scans(recording=None):
    exe = Path(__file__).parent / "build/Debug/atlas.exe"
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


def loss_demo():
    # Reuse the cached real sequence. Simulate two blocked frames in memory only.
    from tum_walk import inputs, project
    from PIL import Image
    for index, file in enumerate(inputs(False)[1][:24]):
        with Image.open(file) as image:
            points = project(np.asarray(image))
        if index in (8, 9):
            points[:] = np.nan
        yield index, points


class Scene(QWidget):
    def __init__(self):
        super().__init__()
        self.frames = []
        self.index = 0
        self.solo = False
        self.setMinimumSize(640, 360)
        self.reset()

    def reset(self, top=False):
        self.angle, self.tilt = (0, np.pi/2) if top else (-.52, .83)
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
        origin = [width/2 + self.pan.x(), height/2 + self.pan.y()] - np.array([0, 0, 1.25]) @ matrix

        def project(x, y, z):
            return QPointF(*([x, y, z] @ matrix + origin))

        pen.setPen(QColor("#203348"))
        for i in range(-4, 5):
            pen.drawLine(project(i, -1.35, -3), project(i, -1.35, 5))
            pen.drawLine(project(-4, -1.35, i+1), project(4, -1.35, i+1))

        visible = self.frames[:self.index+1]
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

        pen.setRenderHint(QPainter.Antialiasing)
        path = [project(x, 0, z) for _, (x, z, yaw), _, _ in visible]
        pen.setPen(QPen(QColor("#ffb55c"), 3))
        for start, end in zip(path, path[1:]):
            pen.drawLine(start, end)
        x, z, yaw = visible[-1][1]
        pen.drawLine(path[-1], project(x+.65*np.sin(yaw), 0, z+.65*np.cos(yaw)))
        pen.setBrush(QColor("#08121e"))
        pen.drawEllipse(path[-1], 6, 6)


class Viewer(QWidget):
    def __init__(self, recording=None, demo=False):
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
        self.source = loss_demo() if demo else scans(recording)
        self.stream = mapped_frames(self.source)
        # Only this worker advances the generators. Qt owns the scene and widgets.
        self.tracker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ICP")
        self.pending = self.tracker.submit(next, self.stream, None)
        self.done = False
        self.scene = Scene()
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
        header.addWidget(QLabel("   /   " + name + "    ·    Estimated path (ICP)"))
        header.addStretch()
        solo = QPushButton("Current scan only")
        solo.setCheckable(True)
        solo.toggled.connect(self.toggle_scan)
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
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.select)
        controls.addWidget(self.slider, 1)
        controls.addWidget(QLabel("  <font color='#65efdc'>● Latest scan</font>   "
                                   "<font color='#ffb55c'>━ Camera path</font>"))
        layout.addWidget(QLabel("Drag to orbit   ·   Right-drag to pan   ·   Scroll to zoom   ·   "
                                "Scrub captured frames   ·   Grid spacing 1 m"))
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
        seq, (x, z, yaw), cloud, status = self.scene.frames[index]
        count = len(cloud) if self.scene.solo else sum(len(f.cloud) for f in self.scene.frames[:index+1])
        if not len(cloud):
            status += " (pose held)"
        self.stats.setText(f"Frame {seq:02}    {status}    {count:,} points    X {x:+.2f} m    "
                           f"Z {z:+.2f} m    Yaw {(np.degrees(yaw)+180)%360-180:+.1f}°")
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
            self.stats.setText("Tracking stopped: " + str(error))
            self.tracker.submit(self.source.close)
            return
        if frame is None:
            self.done = True
            self.pause()
            self.play.setText("Replay")
            if not self.scene.frames:
                self.stats.setText("No frames in recording.")
                self.play.setEnabled(False)
            return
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
        self.tracker.submit(self.source.close)
        self.tracker.shutdown(wait=False)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("recording", nargs="?")
    source.add_argument("--demo-loss", action="store_true", help="Use cached TUM fr2/xyz with two blank frames")
    args = parser.parse_args()
    viewer = Viewer(args.recording, args.demo_loss)
    viewer.show()
    sys.exit(app.exec())
