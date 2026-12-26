"""Record a stationary OAK filter comparison and save recording throughput locally."""
from datetime import datetime
from pathlib import Path
import subprocess
import time

from compare_filters import PAIR_MODES, compare, plot


def capture(folder, executable):
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Saving to {folder}. Step out of view for all four clips. Starting in 5 seconds.", flush=True)
    time.sleep(5)
    for index, mode in enumerate(PAIR_MODES):
        if index:
            time.sleep(3)  # Allow the USB camera to reconnect.
        print(f"Recording {mode}", flush=True)
        clip = folder / f"controlled_{mode}.atlas"
        command = [executable, "--oak-record", clip, "--subpixel", "3",
                   "--decimation", "1", "--filters", mode]
        with clip.with_suffix(".log").open("x") as log:
            subprocess.run(command, stdout=log, check=True)
        print(clip.with_suffix(".log").read_text(), flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    run = root / "recordings" / datetime.now().strftime("filters_%Y%m%d_%H%M%S")
    capture(run, root / "build/oak/Release/atlas.exe")
    results = compare(run, PAIR_MODES)
    plot(results, run / "comparison.png")
    print(f"Saved comparison and timing logs in {run}")
