"""Run python live_map.py for OAK capture or pass a recording for a dry run."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import monotonic

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton

from live_view import Scene, read_frames

TRACKER = Path(__file__).parent / "build/live/Release/atlas_track.exe"


def read_diagnostics(pipe, messages, status):
    # Keep calibration messages separate from binary map packets.
    for raw in pipe:
        line = raw.decode(errors="replace").strip()
        if line.startswith("ATLAS_STATUS "):
            if status is not None:
                status.append(line.removeprefix("ATLAS_STATUS "))
        elif line:
            messages.append(line)


def stream_map(recording, stop, updates, max_depth=None, min_frames=1, subpixel=None, status=None):
    command = [TRACKER, "--live", "--viewer"]
    if subpixel is not None:
        if recording or subpixel not in ("off", "3"):
            raise ValueError("Subpixel mode requires live OAK capture and off or 3")
        command.extend(["--subpixel", subpixel])
    if max_depth is not None:
        command.extend(["--max-depth", str(max_depth)])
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


class LiveMap(QWidget):
    def __init__(self, recording=None, max_depth=None, min_frames=1, subpixel=None):
        super().__init__()
        self.setWindowTitle("ATLAS  /  Live mapping")
        self.resize(1120, 760)
        self.setStyleSheet("""
            QWidget {background:#101f30;color:#dae9f5;font:14px 'Segoe UI'}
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
        source = "Map replay" if recording else f"OAK keyframes   |   Gyro yaw   |   Subpixel {subpixel or '3'}"
        if max_depth is not None:
            source += f"   |   Depth up to {max_depth:g} m"
        if min_frames > 1:
            source += f"   |   {min_frames}+ frames"
        header.addWidget(QLabel(f"   /   {source}    ·    4 cm ICP    ·    5 cm map"))
        header.addStretch()
        self.scene = Scene()
        self.scene.focus_depth = 3.0
        for label, top in [("Top view", True), ("Reset view", False)]:
            button = QPushButton(label)
            button.clicked.connect(lambda _, t=top: self.scene.reset(t))
            header.addWidget(button)
        self.save = QPushButton("Save PLY")
        self.save.setObjectName("save")
        self.save.setEnabled(False)
        self.save.clicked.connect(self.save_map)
        header.addWidget(self.save)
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
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.task = self.worker.submit(stream_map, recording, self.stop, self.updates, max_depth, min_frames, subpixel, self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(16)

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
        try:
            path.parent.mkdir(exist_ok=True)
            save_snapshot(self.scene.frames[-1].cloud, path)
            self.hint.setText(f"Saved {path}   ·   Esc to close")
        except OSError as error:
            self.hint.setText(f"Save failed. {error}")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        self.stop.set()
        self.worker.shutdown(wait=False)
        super().closeEvent(event)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?")
    parser.add_argument("--max-depth", type=float, help="Maximum forward depth added to the map in meters")
    parser.add_argument("--min-frames", type=int, default=1, help="Distinct accepted frames required per voxel")
    parser.add_argument("--subpixel", choices=("off", "3"), help="Live OAK disparity precision in fractional bits")
    args = parser.parse_args()
    if args.recording and args.subpixel is not None:
        parser.error("--subpixel only applies to live OAK capture")
    if not 1 <= args.min_frames <= 2147483647:
        parser.error("--min-frames must be a positive 32-bit integer")
    if args.max_depth is not None and (not np.isfinite(args.max_depth) or args.max_depth <= 0):
        parser.error("--max-depth must be finite and positive")
    if not TRACKER.exists():
        parser.error("Build atlas_track in build/live with Open3D and DepthAI enabled in Release.")
    app = QApplication([])
    viewer = LiveMap(args.recording, args.max_depth, args.min_frames, args.subpixel)
    viewer.show()
    raise SystemExit(app.exec())
