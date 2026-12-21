"""Planar ICP with a last accepted reference and local recovery."""
from typing import NamedTuple

import numpy as np
from odometry import coarse_guess, compose, place, surface_fit


# A local match cannot establish identity across a long gap in a symmetric room.
MAX_MISSES = 5


class Frame(NamedTuple):
    sequence: int
    pose: np.ndarray  # Last accepted pose, held during a gap.
    cloud: np.ndarray
    status: str


def mapped_frames(source):
    reference = prior = None
    pose = np.zeros(3)
    misses = assisted = 0
    for sequence, scan in source:
        if scan.shape != (3072, 3):
            raise ValueError("Expected a 64 x 48 XYZ grid")
        valid = np.isfinite(scan).all(axis=1) & (scan[:, 2] > 0)
        if not valid.all():
            scan = scan.copy()
            scan[~valid] = np.nan

        if reference is not None and misses >= MAX_MISSES:
            yield Frame(sequence, pose.copy(), np.empty((0, 3)), "Lost - restart required")
            continue

        # Heuristic thresholds for the sampled 64 x 48 grid, not probabilities.
        try:
            if valid.mean() < .40:
                raise ValueError("Too little depth")
            if reference is None:
                # The first usable frame defines the origin. Check that it has surfaces.
                _, _, _, rank = surface_fit(scan, scan, np.zeros(3), np.zeros(3), diagnostics=True)
                if rank < 3:
                    raise ValueError("Ambiguous starting view")
                status = "Tracking"
            else:
                seed = coarse_guess(reference, scan)
                delta, overlap, error, rank = surface_fit(
                    reference, scan, seed, seed if prior is None else prior, diagnostics=True)
                # Recovery uses stricter overlap and never trusts stale velocity.
                if overlap < (.60 if misses else .45) or error > .025:
                    raise ValueError("Weak surface match")
                if rank < 3 and (rank < 2 or prior is None or assisted >= 2):
                    raise ValueError("Ambiguous motion")
                if np.linalg.norm(delta[:2]) > .65 or abs(delta[2]) > np.deg2rad(32):
                    raise ValueError("Outside local motion range")
                pose = compose(pose, delta)
                # A recovery delta spans multiple frames and is not a one-step velocity.
                prior = None if misses else delta
                assisted = assisted + 1 if rank < 3 else 0
                status = "Recovered" if misses else ("Motion assisted" if assisted else "Tracking")
        except (ValueError, np.linalg.LinAlgError) as exc:
            misses += 1
            prior = None
            state = "Uncertain" if misses == 1 else "Lost"
            reason = "restart required" if reference is not None and misses >= MAX_MISSES else str(exc)
            yield Frame(sequence, pose.copy(), np.empty((0, 3)), f"{state} - {reason}")
            continue

        reference = scan
        misses = 0
        yield Frame(sequence, pose.copy(), place(scan[valid], pose), status)
