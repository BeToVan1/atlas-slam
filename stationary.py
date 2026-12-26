"""Inspect a short stationary ATLAS01 clip without estimating camera motion."""
import argparse
import struct
import numpy as np


def read_clip(path):
    frames = []
    with open(path, "rb") as f:
        if f.read(8) != b"ATLAS01\0":
            raise ValueError("Expected ATLAS01 recording")
        while (tag := f.read(1)) != b"E":
            if tag != b"F":
                raise ValueError("Missing frame or end marker")
            header = f.read(48)
            if len(header) != 48:
                raise ValueError("Incomplete frame header")
            seq, w, h, *k = struct.unpack("<Qii4d", header)
            if not (0 < w <= 8192 and 0 < h <= 8192 and w*h <= 16777216
                    and np.isfinite(k).all() and min(k[:2]) > 0):
                raise ValueError("Invalid dimensions or calibration")
            if frames and ((h, w) != frames[0].shape or k != calibration or seq <= previous):
                raise ValueError("Expected fixed calibration and increasing frame IDs")
            if (len(frames)+1)*w*h > 16000000:
                raise ValueError("Use a short clip (up to 16 million depth samples)")
            calibration, previous = k, seq
            z = np.fromfile(f, "<f8", w*h)
            if z.size != w*h or not np.isfinite(z).all() or (z < 0).any():
                raise ValueError("Missing or invalid depth samples")
            frames.append(z.reshape(h, w))
    if len(frames) < 3:
        raise ValueError("Need at least three frames")
    return np.stack(frames), calibration


def fixed_map(depth, calibration):
    """Count distinct frame hits per 5 cm cell in the central 20 cm slice using a fixed identity pose."""
    fx, fy, cx, cy = calibration
    cells = {}
    for frame in depth:
        v, u = np.nonzero((frame > 0) & (frame <= 4))
        z = frame[v, u]
        xyz = np.column_stack(((u-cx)*z/fx, (cy-v)*z/fy, z))
        # Many pixels can land in one cell. Count it once per frame.
        band = xyz[(xyz[:, 1] >= -.1) & (xyz[:, 1] < .1)]
        keys = np.floor(band / .05).astype(np.int64)
        for key in set(map(tuple, keys)):
            cells[key] = cells.get(key, 0) + 1
        yield cells.copy()


def inspect(depth, calibration):
    valid = (depth > 0) & (depth <= 4)
    enough = valid.sum(axis=0) >= (len(depth)+1)//2
    print(f"{len(depth)} frames, {valid.mean():.1%} of samples in (0, 4] m")
    if enough.any():
        samples = np.where(valid[:, enough], depth[:, enough], np.nan)
        low, high = np.nanpercentile(samples, [10, 90], axis=0)
        spread = high - low
        print(f"{spread.size} pixels valid in at least half the frames")
        print(f"Median 10th-to-90th percentile span {np.median(spread)*100:.1f} cm")
        print(f"Pixels spanning over 50 cm by that measure {np.mean(spread > .5):.1%}")
    for n, cells in enumerate(fixed_map(depth, calibration), 1):
        if n in (1, 3, 10, len(depth)):
            hits = np.array(list(cells.values()))
            print(f"Frame {n}, center 20 cm slice, occupied {hits.size}, "
                  f"seen in 3+ frames {(hits >= 3).sum()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    inspect(*read_clip(parser.parse_args().recording))
