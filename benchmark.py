"""Run after building Debug and running CTest. Measures the simulated walk without Qt drawing."""
import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import odometry
from live_view import scans
from tracking import mapped_frames


def measure(recording, runs):
    def pipeline():
        return list(mapped_frames(scans(recording)))

    pipeline()  # Warm up libraries and disk cache.
    timings = []
    intervals = []
    for _ in range(runs):
        start = perf_counter()
        frames = []
        ticks = []
        for frame in mapped_frames(scans(recording)):
            ticks.append(perf_counter())
            frames.append(frame)
        elapsed = perf_counter() - start
        if [f[0] for f in frames] != list(range(36)):
            raise ValueError("Expected the 36-frame simulator walk")
        intervals.extend(np.diff(ticks) * 1000)

        start = perf_counter()
        xyz = np.stack([points for _, points in scans(recording)])
        read = perf_counter() - start
        stages = dict(coarse_guess=0., surface_fit=0.)

        def timed(fn):
            def call(*args):
                start = perf_counter()
                result = fn(*args)
                stages[fn.__name__] += perf_counter() - start
                return result
            return call

        # Separate profiling pass keeps instrumentation out of the pipeline timing.
        with patch.object(odometry, "coarse_guess", timed(odometry.coarse_guess)), \
             patch.object(odometry, "surface_fit", timed(odometry.surface_fit)):
            odometry.track(xyz, surfaces=True)
        timings.append([elapsed, read, stages["coarse_guess"], stages["surface_fit"]])

    total, read, guess, fit = np.median(timings, axis=0)
    poses = np.stack([f.pose for f in frames])
    _, position, yaw = odometry.evaluate(poses)
    print(f"36 frames, 64x48, {runs} runs, Debug, no GUI or playback delay")
    print(f"Full replay median {total:.4f} s | {36/total:.2f} FPS | {total*1000/36:.2f} ms/frame")
    print(f"Output interval p95 (excluding startup): {np.percentile(intervals,95):.2f} ms")
    print(f"Read + project + transfer: {read*1000/36:.2f} ms/frame (isolated)")
    print(f"Coarse search {guess*1000/35:.2f} ms/pair | Surface ICP {fit*1000/35:.2f} ms/pair")
    print(f"Peak position error {position.max()*100:.3f} cm | Peak yaw error {yaw.max():.4f} deg")
    print(f"XYZ bytes per scan {xyz[0].nbytes:,} | retained XYZ {sum(f[2].nbytes for f in frames):,} bytes")
    return dict(poses=poses, xyz=xyz, seconds=total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    with TemporaryDirectory() as folder:
        recording = Path(folder) / "benchmark.atlas"
        subprocess.run(["build/Debug/atlas.exe", "--record", recording], check=True)
        result = measure(recording, args.runs)
    if args.compare:
        with np.load(args.compare) as old:
            np.testing.assert_array_equal(result["xyz"], old["xyz"])
            np.testing.assert_allclose(result["poses"], old["poses"], atol=1e-10, rtol=0)
            print(f"Verified matching points and poses | {old['seconds']/result['seconds']:.2f}x throughput")
    if args.save:
        np.savez(args.save, **result)
