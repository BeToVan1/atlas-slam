"""Measure signed camera travel between the two holds of an atlas_sync --forward trial."""
import argparse
import csv
import math
import statistics
import subprocess
import time
from pathlib import Path

from benchmark_stationary import ROOT, TRACKERS


def hold(rows, tracker, start, end):
    """Return the median position in cm. Require three accepted measurements."""
    poses = []
    for row in rows:
        if start <= float(row["seconds"]) < end and row[tracker + "_ok"] == "1":
            pose = tuple(float(row[f"{tracker}_{a}_m"]) * 100 for a in "xyz")
            if not all(map(math.isfinite, pose)):
                raise ValueError("Nonfinite accepted pose")
            poses.append(pose)
    if len(poses) < 3:
        return None
    return tuple(statistics.median(axis) for axis in zip(*poses))


def travel(rows, tracker):
    # The movement cue spans 5-11 seconds. Allow one second to settle.
    before = hold(rows, tracker, 0, 5)
    after = hold(rows, tracker, 12, 14)
    if before is None or after is None:
        return None
    return tuple(b - a for a, b in zip(before, after))


def errors(delta, target_cm):
    x, y, z = delta
    forward = abs(z - target_cm)
    return forward, 100 * forward / target_cm, math.hypot(x, y, forward)


def report(path, target_cm):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty comparison")
    print(path.name)
    print("Distances in cm. X right, Y up, Z forward.")
    header = "Tracker     Accepted        X       Y       Z"
    if target_cm is not None:
        print(f"Target {target_cm:g} cm forward")
        header += "   |Z error|   Z error %   3D error"
    print(header)
    for tracker in TRACKERS:
        if tracker + "_ok" not in rows[0]:
            continue  # Older recordings predate 3-axis tracking.
        count = sum(r[tracker + "_ok"] == "1" for r in rows)
        prefix = f"{tracker:10} {count:4}/{len(rows):<4}"
        delta = travel(rows, tracker)
        if delta is None:
            print(prefix, "insufficient accepted poses during holds")
            continue
        x, y, z = delta
        line = f"{prefix} {x:7.2f} {y:7.2f} {z:7.2f}"
        if target_cm is not None:
            absolute, percent, total = errors(delta, target_cm)
            line += f" {absolute:11.2f} {percent:11.2f} {total:10.2f}"
        print(line)


def capture(mode):
    label = "_speckle" if mode == "speckle" else ""
    pattern = f"compare_*_forward{label}_sp3_coverage30.csv"
    folder = ROOT / "recordings"
    before = set(folder.glob(pattern))
    print("Starting in 5 seconds. Wait for MOVE CAMERA before sliding forward.", flush=True)
    time.sleep(5)
    subprocess.run([ROOT / "build/live/Release/atlas_sync.exe", "--forward", "--subpixel", "3",
                    "--filters", mode, "--compare-coverage"], cwd=ROOT, check=True)
    created = set(folder.glob(pattern)) - before
    if len(created) != 1:
        raise RuntimeError("Expected one new forward comparison at 30% coverage")
    return created.pop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", choices=("off", "speckle"))
    source.add_argument("--csv", type=Path)
    parser.add_argument("--cm", type=float, help="Measured forward travel in centimeters")
    args = parser.parse_args()
    if args.cm is not None and not (math.isfinite(args.cm) and args.cm > 0):
        parser.error("Travel must be positive and finite")
    report(args.csv if args.csv else capture(args.capture), args.cm)
