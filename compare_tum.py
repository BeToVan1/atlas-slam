"""python compare_tum.py [--download] after building build/geometry in Release."""
import argparse
import io
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from live_view import scans
from tracking import mapped_frames
from tum_walk import inputs, reference_poses, sampled_depth, SAMPLED_K, ROOT

BIN = Path("build/geometry/Release")


def write_clip(files, path):
    # The C++ recording reader expects zero for missing depth and native doubles.
    with path.open("xb") as out:
        out.write(b"ATLAS01\0")
        for index, file in enumerate(files):
            with Image.open(file) as image:
                z = sampled_depth(np.asarray(image))
            out.write(b"F" + struct.pack("=Qii4d", index, 64, 48, *SAMPLED_K))
            out.write(z.tobytes())
        out.write(b"E")


def planar(path):
    frames = list(mapped_frames(scans(path, exe=BIN / "atlas.exe")))
    x, z, yaw = np.stack([f.pose for f in frames]).T
    position = np.column_stack((x, np.zeros_like(x), z))
    return position, Rotation.from_euler("y", yaw[:, None]), [f.status for f in frames]


def spatial(path):
    proc = subprocess.run([BIN / "atlas_track.exe", path], capture_output=True, text=True,
                          env=dict(os.environ, OMP_NUM_THREADS="4"))
    rows = np.genfromtxt(io.StringIO(proc.stdout), delimiter=",", skip_header=1, ndmin=2)
    if proc.returncode:
        raise RuntimeError(f"C++ stopped after {len(rows)} frames: {proc.stderr.strip()}")
    if not np.array_equal(rows[:, 0], np.arange(len(rows))):
        raise ValueError("Missing or out-of-order C++ poses")
    return rows[:, 1:4], Rotation.from_quat(rows[:, 4:8]), [
        "Motion assisted" if flag else "Tracking" for flag in rows[:, 10]]


def rms(values):
    return np.sqrt(np.mean(np.square(values)))


def yaw(rotation):
    forward = rotation.apply([0, 0, 1])
    return np.arctan2(forward[:, 0], forward[:, 2])


def score(reference, estimate, clouds):
    truth, orientation = reference
    position, rotation, _ = estimate
    delta = position - truth
    angle = (orientation.inv() * rotation).magnitude()
    heading = np.abs(np.angle(np.exp(1j * (yaw(rotation) - yaw(orientation)))))
    # Compare where each pose places the same measured points. No ideal scene needed.
    placement = []
    for i, cloud in enumerate(clouds):
        valid = cloud[cloud[:, 2] > 0]
        offset = rotation[i].apply(valid) - orientation[i].apply(valid) + delta[i]
        placement.append(rms(np.linalg.norm(offset, axis=1)))
    return np.column_stack((100*np.linalg.norm(delta[:, [0, 2]], axis=1),
                            100*np.linalg.norm(delta, axis=1), np.degrees(angle),
                            100*np.asarray(placement), np.degrees(heading)))


def plot(seconds, metrics):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 6), facecolor="#091623", layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    fig.suptitle("ATLAS    /    Tracking error on TUM Freiburg 2 XYZ", color="white", fontsize=16)
    for i, (ax, label) in enumerate(zip(axes, ["3D position (cm)", "Orientation (deg)", "Point placement (cm)"]), 1):
        ax.set_facecolor("#102438")
        ax.tick_params(colors="#bfd2df", length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(color="#263c52")
        ax.set_ylabel(label, color="white")
        for name, color, dof in [("Python", "#f5b665", 3), ("C++", "#62efd4", 6)]:
            ax.plot(seconds, metrics[name][:, i], color=color, lw=2, label=f"{name}  {dof}-DoF")
        ax.set_xlim(0, np.ceil(seconds[-1]))
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left", frameon=False, ncols=2, labelcolor="white")
    axes[-1].set_xlabel("Elapsed time (s)", color="white")
    fig.savefig("build/fr2_compare.png", dpi=130)


def run(download, runs):
    times, files = inputs(download)
    results = {}
    elapsed = {"Python": [], "C++": []}
    methods = {"Python": planar, "C++": spatial}
    with TemporaryDirectory() as folder:
        path = Path(folder) / "fr2.atlas"
        write_clip(files, path)
        clouds = [points for _, points in scans(path, exe=BIN / "atlas.exe")]
        if len(clouds) != len(times):
            raise ValueError("Incomplete clip")
        for trial in range(runs + 1):
            # Warm up once, then alternate run order. No GUI, PNG decoding or scoring.
            for name in (methods if trial % 2 else reversed(methods)):
                start = perf_counter()
                results[name] = methods[name](path)
                duration = perf_counter() - start
                if len(results[name][0]) != len(times):
                    raise ValueError("Incomplete results")
                if trial:
                    elapsed[name].append(duration)

    reference = reference_poses(times, np.loadtxt(ROOT / "groundtruth.txt"))
    seconds = times - times[0]
    print(f"{len(times)} frames over {seconds[-1]:.2f} s | {runs} timed replays each")
    print("XYZ span (cm)", np.ptp(reference[0], axis=0)*100)
    print("Yaw/pitch/roll span (deg)", np.ptp(reference[1].as_euler("YXZ", degrees=True), axis=0))
    metrics = {}
    for name, result in results.items():
        values = score(reference, result, clouds)
        metrics[name] = values
        held = sum(s.startswith(("Lost", "Uncertain")) for s in result[2])
        print(name, "seconds", elapsed[name], "FPS", len(times)/np.median(elapsed[name]),
              "held", held, "assisted", result[2].count("Motion assisted"))
        print("RMS XZ cm, XYZ cm, angle deg, point placement cm, yaw deg:", np.sqrt((values**2).mean(axis=0)))
        print("Peak and final XYZ cm:", values[:, 1].max(), values[-1, 1])
    fields = "xz_cm xyz_cm angle_deg placement_cm yaw_deg".split()
    names = ["Python", "C++"]
    np.savetxt("build/fr2_compare.csv", np.column_stack([seconds] + [metrics[n] for n in names]),
               delimiter=",", comments="", header="seconds," + ",".join(
                   f"{prefix}_{field}" for prefix in ("python", "cpp") for field in fields))
    np.savetxt("build/fr2_timing.csv", np.column_stack(list(elapsed.values())),
               header="python_seconds,cpp_seconds", delimiter=",", comments="")
    plot(seconds, metrics)
    return seconds, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    run(args.download, args.runs)
