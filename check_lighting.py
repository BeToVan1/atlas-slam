"""Compare two lighting conditions without moving the OAK or changing stereo settings."""
from datetime import datetime
from pathlib import Path
import subprocess
import time

import numpy as np

from stationary import read_clip


def center_metrics(depth):
    """Measure the middle half of the image in each direction, in meters."""
    n, height, width = depth.shape
    patch = depth[:, height//4:height-height//4, width//4:width-width//4]
    valid = (patch >= .25) & (patch <= 4)
    # Count sparse and missing pixels against the score. Ignore missing samples
    # when finding each pixel's typical distance.
    enough = valid.sum(axis=0) * 2 >= n
    if not enough.any():
        return valid.mean(), 0.
    samples = np.where(valid[:, enough], patch[:, enough], np.nan)
    median = np.nanmedian(samples, axis=0)
    close = np.abs(samples - median) <= .05
    repeatable = np.count_nonzero(close.sum(axis=0) * 2 >= n) / enough.size
    return valid.mean(), repeatable


def compare(folder):
    before, k = read_clip(folder / "usual.atlas")
    after, other_k = read_clip(folder / "brighter.atlas")
    if before.shape != after.shape or k != other_k:
        raise ValueError("Lighting clips need matching frame counts, dimensions and calibration")
    results = [center_metrics(clip) for clip in (before, after)]
    print("Center region      In range   Repeatable")
    for label, (coverage, stable) in zip(("Usual", "Brighter"), results):
        print(f"{label:16} {coverage:9.1%} {stable:12.1%}")
    delta = results[1][1] - results[0][1]
    print(f"Change in repeatable pixels: {delta*100:+.1f} percentage points")
    print("Repeatable means at least half the frames were within 5 cm of that pixel's median.")
    return results


def capture(folder, executable):
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Saving both clips in {folder}")
    print("Rest the camera on a solid surface. Center the chair and keep it still.")
    for label, prompt in (("usual", "Use your usual lighting."),
                          ("brighter", "Turn on more room lights without moving the chair or camera.")):
        input(f"{prompt} Press Enter when ready. ")
        print("Step out of view. Recording starts in 5 seconds.", flush=True)
        time.sleep(5)
        with (folder / f"{label}.log").open("x") as log:
            subprocess.run([executable, "--oak-record", folder / f"{label}.atlas",
                            "--subpixel", "3", "--decimation", "1", "--filters", "off"],
                           stdout=log, check=True)
        print(f"Finished {label} recording.")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    run = root / "recordings" / datetime.now().strftime("lighting_%Y%m%d_%H%M%S_%f")
    capture(run, root / "build/oak/Release/atlas.exe")
    compare(run)
