"""Compare aligned RGB-D surfaces with independent measurements in other sweeps."""
from contextlib import ExitStack

import cv2
import numpy as np

from multi_scan import read_scan


def rays(shape, lens):
    fx, fy, cx, cy = lens
    v, u = np.indices(shape, dtype=np.float32)
    return (u-cx)/fx, (cy-v)/fy


def project_depth(x, y, mm, source, other, lens):
    """Transform source camera rays into another camera; all depths here are mm."""
    fx, fy, cx, cy = lens
    rotation = (other[:, :3].T @ source[:, :3]).astype(np.float32)
    shift = (other[:, :3].T @ (source[:, 3] - other[:, 3]) * 1000).astype(np.float32)

    def component(k):
        a, b, c = rotation[k]
        return a*x + b*y + c

    slope = component(2)
    z = slope*mm + shift[2]
    divisor = np.maximum(z, 1)
    u = cx + fx*(component(0)*mm + shift[0])/divisor
    v = cy - fy*(component(1)*mm + shift[1])/divisor
    return u, v, z, slope


def nearby(x, y, mm, pose, sweep, lens):
    """Rank views by approximate overlap, using one ray per 16 x 16 patch."""
    h, w = mm.shape
    take = np.s_[::16, ::16]
    good = (mm[take] >= 450) & (mm[take] <= 4000)
    scores = []
    for i, other in enumerate(sweep["pose"]):
        u, v, z, slope = project_depth(x[take], y[take], mm[take], pose, other, lens)
        seen = good & (slope > .5) & (z >= 450) & (z <= 4000)
        count = np.count_nonzero(seen & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        if count:
            scores.append((count, i))
    return [i for _, i in sorted(scores, reverse=True)[:4]]


def sweep_vote(x, y, mm, pose, sweep, lens):
    """One correction or one contradiction per sweep. Nearer objects can occlude."""
    total = np.zeros(mm.shape, np.float32)
    hits = np.zeros(mm.shape, np.uint8)
    behind = np.zeros_like(hits)
    for i in nearby(x, y, mm, pose, sweep, lens):
        frame = sweep[i]
        u, v, z, slope = project_depth(x, y, mm, pose, frame["pose"], lens)
        measured = cv2.remap(frame["mm"], u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        usable = (measured >= 450) & (measured <= 4000) & (z >= 450) & (z <= 4000) & (slope > .5)
        delta = measured - z
        tolerance = 35 + .025*z
        agree = usable & (np.abs(delta) <= tolerance)
        # A 1 mm change along the original ray changes the other forward depth
        # by slope mm. Ignore nearly side-on views to avoid amplifying noise.
        total += np.where(agree, delta / np.maximum(.5, slope), 0)
        hits += agree
        behind += usable & (delta > tolerance)
    return total / np.maximum(1, hits), hits > 0, (hits == 0) & (behind >= 2)


def votes(frame, measured, starts, index, xy, lens):
    mm = frame["mm"]
    shifts = np.zeros(mm.shape, np.float32)
    support = np.zeros(mm.shape, np.uint16)
    conflicts = np.zeros_like(support)
    # The reference sweep cannot confirm itself.
    for begin, end in zip(starts, starts[1:] + [len(measured)]):
        if begin <= index < end:
            continue
        change, agrees, contradicts = sweep_vote(*xy, mm, frame["pose"], measured[begin:end], lens)
        shifts += change
        support += agrees
        conflicts += contradicts
    return shifts, support, conflicts


# (average supported readings, minimum contradicting sweeps for removal)
RULES = {"blend": (True, None), "veto": (False, 2),
         "combined": (True, 2), "strict": (True, 1)}


def adjust(mm, shifts, support, conflicts, rule):
    blend, threshold = RULES[rule]
    valid = (mm >= 450) & (mm <= 4000)
    result = mm.copy()
    if blend:
        # The source gets one vote too. All shifts are relative to its depth.
        mean = np.rint(mm + shifts / (1 + support))
        keep = valid & (mean >= 450) & (mean <= 4000)
        result[keep] = mean[keep].astype(np.uint16)
    if threshold is not None:
        result[valid & (support == 0) & (conflicts >= threshold)] = 0
    return result


def compare_sweeps(raw, filtered, starts, outputs):
    """Write variants in a single pass. Only raw sensor data can cast votes."""
    measured, lens = read_scan(raw)
    base, other_lens = read_scan(filtered)
    if (base.dtype != measured.dtype or lens != other_lens or
            not np.array_equal(base["sequence"], measured["sequence"]) or
            not np.array_equal(base["pose"], measured["pose"])):
        raise ValueError("Expected the same cameras, frame order and poses")
    if (len(starts) < 2 or starts[0] != 0 or
            any(a >= b for a, b in zip(starts, starts[1:] + [len(base)]))):
        raise ValueError("Depth comparison needs at least two separate sweeps")
    if not outputs or not set(outputs).issubset(RULES):
        raise ValueError("Unknown cross-scan depth rule")
    xy = rays(base["mm"].shape[1:], lens)
    counts = dict(valid=0, supported=0, single_conflict=0, multiple_conflicts=0, unknown=0)
    with ExitStack() as stack:
        with filtered.open("rb") as src:
            header = src.read(44)
        streams = {name: stack.enter_context(path.open("xb")) for name, path in outputs.items()}
        for stream in streams.values():
            stream.write(header)
        for i, frame in enumerate(base):
            change, support, conflicts = votes(frame, measured, starts, i, xy, lens)
            mm = frame["mm"]
            valid = (mm >= 450) & (mm <= 4000)
            unsupported = valid & (support == 0)
            counts["valid"] += np.count_nonzero(valid)
            counts["supported"] += np.count_nonzero(valid & (support > 0))
            counts["single_conflict"] += np.count_nonzero(unsupported & (conflicts == 1))
            counts["multiple_conflicts"] += np.count_nonzero(unsupported & (conflicts >= 2))
            counts["unknown"] += np.count_nonzero(unsupported & (conflicts == 0))
            for rule, stream in streams.items():
                row = frame.copy()
                row["mm"] = adjust(mm, change, support, conflicts, rule)
                stream.write(row.tobytes())
    return {name: int(value) for name, value in counts.items()}
