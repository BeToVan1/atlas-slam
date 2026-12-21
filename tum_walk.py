"""Evaluate planar tracking on TUM RGB-D fr2/xyz. Run python tum_walk.py --download.
Dataset and calibration: https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import struct
from time import sleep
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
from tracking import mapped_frames

ROOT = Path("recordings/fr2_xyz")
BASE = ("https://huggingface.co/datasets/voviktyl/TUM_RGBD-SLAM/resolve/"
        "76818471ae555dd6cd4e100b7cedcccda660448d/rgbd_dataset_freiburg2_xyz/")


def fetch(name):
    path = ROOT / name
    if path.exists():
        return
    for attempt in range(3):
        try:
            with urlopen(BASE + name, timeout=20) as response:
                data = response.read()
            if name.endswith(".png") and not data.startswith(b"\x89PNG"):
                raise ValueError("Expected a depth PNG")
            path.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def inputs(download):
    if download:
        (ROOT / "depth").mkdir(parents=True, exist_ok=True)
        fetch("depth.txt")
        fetch("groundtruth.txt")
    if not (ROOT / "depth.txt").exists():
        raise FileNotFoundError("Run python tum_walk.py --download first")
    rows = np.loadtxt(ROOT / "depth.txt", dtype=str, skiprows=3)[:720:6]
    names = rows[:, 1]
    if not all(re.fullmatch(r"depth/[0-9]+\.[0-9]+\.png", name) for name in names):
        raise ValueError("Unexpected TUM filename")
    if download:
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(fetch, names))
    return rows[:, 0].astype(float), [ROOT / name for name in names]


# Registered depth sampled at original pixels (5 + 10*u, 5 + 10*v).
SAMPLED_K = (520.9/10, 521.0/10, (325.1-5)/10, (249.7-5)/10)


def sampled_depth(raw):
    if raw.shape != (480, 640):
        raise ValueError("Expected a 640 x 480 depth image")
    return raw[5::10, 5::10] / 5000.0


def write_clip(files, path, *, blocked=()):
    # The C++ recording reader expects zero for missing depth and native doubles.
    with path.open("xb") as out:
        out.write(b"ATLAS01\0")
        for index, file in enumerate(files):
            with Image.open(file) as image:
                z = sampled_depth(np.asarray(image))
            if index in blocked:
                z.fill(0)
            out.write(b"F" + struct.pack("=Qii4d", index, 64, 48, *SAMPLED_K))
            out.write(z.tobytes())
        out.write(b"E")


def project(raw):
    z = sampled_depth(raw)
    v, u = np.indices(z.shape)
    fx, fy, cx, cy = SAMPLED_K
    z[z == 0] = np.nan
    return np.stack(((u-cx)*z/fx, (cy-v)*z/fy, z), axis=-1).reshape(-1, 3)


def reference_poses(times, truth):
    # TUM stores camera-to-world transforms. Interpolate at the depth timestamps.
    # fr2/xyz has repeated timestamps. Keep the first pose for each time.
    truth = truth[np.r_[True, np.diff(truth[:, 0]) != 0]]
    t = truth[:, 0]
    if np.any(np.diff(t) <= 0) or times[0] < t[0] or times[-1] > t[-1]:
        raise ValueError("Invalid or incomplete motion capture timestamps")
    right = np.searchsorted(t, times).clip(1, len(t)-1)
    if np.any(t[right] - t[right-1] > .05):
        raise ValueError("Motion capture gap exceeds 50 ms")
    positions = np.column_stack([np.interp(times, t, axis) for axis in truth[:, 1:4].T])
    rotations = Slerp(t, Rotation.from_quat(truth[:, 4:8]))(times)
    # Express both trajectories in frame zero. X right and Z forward match ATLAS.
    origin = rotations[0].inv()
    offsets = origin.apply(positions - positions[0])
    # TUM camera Y points down. Change both input and output bases for rotations.
    flip = np.diag([1., -1., 1.])
    relative = (origin * rotations).as_matrix()
    return offsets @ flip, Rotation.from_matrix(flip @ relative @ flip)


def reference_path(times, truth):
    offsets, rotations = reference_poses(times, truth)
    forward = rotations.apply([0, 0, 1])
    yaw = np.arctan2(forward[:, 0], forward[:, 2])
    return np.column_stack((offsets[:, 0], offsets[:, 2], yaw))


def plot(seconds, estimated, truth, error):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 6), facecolor="#091623", layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    fig.suptitle("ATLAS    /    TUM Freiburg 2 XYZ     •     Camera motion relative to frame 0",
                 color="white", fontsize=15)
    for ax, label in zip(axes, ("Right  X  (cm)", "Forward  Z  (cm)", "XZ error  (cm)")):
        ax.set_facecolor("#102438")
        ax.tick_params(colors="#bfd2df", length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(color="#263c52")
        ax.set_ylabel(label, color="white")
        ax.set_xlim(0, np.ceil(seconds[-1]))
    for i, ax in enumerate(axes[:2]):
        ax.plot(seconds, 100*truth[:, i], color="#f5b665", lw=2.5, label="Motion capture")
        ax.plot(seconds, 100*estimated[:, i], color="#62efd4", ls="--", lw=2, label="ATLAS")
    axes[0].legend(loc="upper left", ncols=2, frameon=False, labelcolor="white")
    axes[2].fill_between(seconds, 100*error, color="#61bffd", alpha=.22)
    axes[2].plot(seconds, 100*error, color="#61bffd")
    peak = error.argmax()
    axes[2].set_ylim(0, max(1, 125*error[peak]))
    axes[2].annotate(f"Peak {100*error[peak]:.2f} cm", (seconds[peak], 100*error[peak]),
                     xytext=(0, 6), textcoords="offset points", ha="center", color="white")
    axes[2].set_xlabel("Elapsed time (s)", color="white")
    fig.savefig("build/fr2.png", dpi=130)


def run(download=False, demo=False):
    times, files = inputs(download)
    clouds = []
    for file in files:
        with Image.open(file) as image:
            clouds.append(project(np.asarray(image)))
    scans = np.stack(clouds)
    if demo:
        scans[8:10] = np.nan
    missing = np.isnan(scans[:, :, 2]).mean(axis=1)
    frames = list(mapped_frames(enumerate(scans)))
    for f in frames:
        if f.status != "Tracking":
            print(f.sequence, f.status, len(f.cloud), "mapped points")
    estimated = np.stack([f.pose for f in frames])
    if demo:
        print("Injected loss at frames 8 and 9. Errors include held poses.")

    truth = reference_path(times, np.loadtxt(ROOT / "groundtruth.txt"))
    error = np.linalg.norm(estimated[:, :2] - truth[:, :2], axis=1)
    yaw = np.abs(np.degrees(np.angle(np.exp(1j * (estimated[:, 2] - truth[:, 2])))))
    seconds = times - times[0]
    print(f"{len(files)} frames over {seconds[-1]:.2f} s, {missing.mean():.1%} missing sampled depths")
    print(f"Reference XZ distance {np.linalg.norm(np.diff(truth[:, :2],axis=0),axis=1).sum():.3f} m")
    print(f"XZ error (cm): RMS {100*np.sqrt(np.mean(error**2)):.2f}, max {100*error.max():.2f}, final {100*error[-1]:.2f}")
    print(f"Yaw error (deg): RMS {np.sqrt(np.mean(yaw**2)):.2f}, max {yaw.max():.2f}")
    Path("build").mkdir(exist_ok=True)
    if demo:
        return  # Keep the original chart and CSV intact.
    plot(seconds, estimated, truth, error)
    np.savetxt("build/fr2.csv", np.column_stack((seconds, estimated, truth, missing, error, yaw)),
               delimiter=",", comments="", header="seconds,x,z,yaw_rad,ref_x,ref_z,ref_yaw_rad,missing_fraction,error_m,yaw_error_deg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--demo-loss", action="store_true")
    args = parser.parse_args()
    run(args.download, args.demo_loss)
