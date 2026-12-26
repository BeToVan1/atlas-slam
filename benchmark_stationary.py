"""Run stationary depth/gyro trials and summarize the 30% coverage comparisons."""
import csv
import math
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRACKERS = ("plain", "guided", "fixed", "keyframe", "gyro3d")


def displacement(rows, tracker):
    """Report accepted count, final and peak displacement in centimeters."""
    values = []
    for row in rows:
        if row[tracker + "_ok"] == "1":
            distance = 100 * float(row[tracker + "_distance_m"])
            if not math.isfinite(distance) or distance < 0:
                raise ValueError("Invalid displacement")
            values.append(distance)
    # A rejected final frame has no reliable endpoint.
    final = values[-1] if values and rows[-1][tracker + "_ok"] == "1" else None
    return len(values), final, max(values, default=None)


def report(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError("Too few comparison frames")
    steps = sum(bool(row["gyro_step_rad"]) for row in rows[1:])
    print(f"{path.name} | gyro intervals {steps}/{len(rows)-1}")
    print("Tracker     Accepted     Final cm     Peak cm")

    def fmt(value):
        return "n/a" if value is None else f"{value:.2f}"

    for tracker in TRACKERS:
        count, final, peak = displacement(rows, tracker)
        print(f"{tracker:10} {count:4}/{len(rows):<4} {fmt(final):>10} {fmt(peak):>11}")


def run(mode):
    pattern = f"compare_*_stationary_{mode}_sp3_coverage30.csv"
    directory = ROOT / "recordings"
    before = set(directory.glob(pattern))
    subprocess.run([ROOT / "build/live/Release/atlas_sync.exe", "--stationary",
                    "--subpixel", "3", "--compare-coverage", "--filters", mode],
                   cwd=ROOT, check=True)
    created = set(directory.glob(pattern)) - before
    if len(created) != 1:
        raise RuntimeError(f"Expected one new 30% comparison for {mode}")
    return created.pop()


if __name__ == "__main__":
    print("Step out of view. Keep the camera fixed through both trials. Starting in 5 s.", flush=True)
    time.sleep(5)
    baseline = run("off")
    time.sleep(3)
    filtered = run("speckle")
    for path in (baseline, filtered):
        report(path)
