"""Small, smooth pose corrections from cross-sweep RGB-D matches."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, vstack
from scipy.spatial.transform import Rotation

from multi_scan import correspondences, features, read_scan, register
from tune_room import inputs, rebuild


def cross_matches(source, frames, lens, starts, build):
    """Use builder photos only. A rejected pair must not pull two sweeps together."""
    views = []
    for start, stop in zip(starts, starts[1:] + [len(frames)]):
        ids = [i for i in build if start <= i < stop]
        if len(ids) > 40:
            ids = np.asarray(ids)[np.linspace(0, len(ids)-1, 40, dtype=int)]
        views.append(features(source, frames, lens, ids))
    accepted = []
    for first, second in combinations(views, 2):
        rows = correspondences(first, second)
        if register(rows) is not None:
            accepted.append(rows)
    if not accepted:
        raise ValueError("No reliable overlap between scans")
    return np.vstack(accepted)


def dependencies(count, a, b, adjacent):
    """Mark which pose variables affect each error so SciPy can skip unrelated work."""
    ids = np.arange(6*count).reshape(count, 6)

    def pattern(cols):
        rows = np.repeat(np.arange(len(cols)), cols.shape[1])
        return csr_matrix((np.ones(cols.size), (rows, cols.ravel())), shape=(len(cols), 6*count))

    matches = np.hstack((ids[a], ids[b])).repeat(3, axis=0)
    steps = np.column_stack((ids[adjacent].ravel(), ids[adjacent-1].ravel()))
    prior = ids[1:].reshape(-1, 1)
    return vstack([pattern(matches), pattern(steps), pattern(prior)], format="csr")[:, 6:]


def refine_poses(poses, starts, rows):
    """Fit per-view corrections, keeping each sweep continuous and view zero fixed."""
    count = len(poses)
    # Only consider local matches. RANSAC has already placed the scans.
    rows = rows[np.linalg.norm(rows[:, 2:5] - rows[:, 5:], axis=1) < .20]
    if len(rows) < 24:
        raise ValueError("Not enough close matches to refine poses")
    a, b = rows[:, :2].astype(int).T
    centers = poses[:, :, 3]
    p = rows[:, 2:5] - centers[a]
    q = rows[:, 5:] - centers[b]
    adjacent = np.setdiff1d(np.arange(count), starts)

    def unpack(x):
        change = np.vstack((np.zeros(6), x.reshape(-1, 6)))
        rotations = Rotation.from_rotvec(change[:, 3:]).as_matrix()
        return change, centers + change[:, :3], rotations

    def residual(x):
        change, origin, rotations = unpack(x)
        left = np.einsum("nij,nj->ni", rotations[a], p) + origin[a]
        right = np.einsum("nij,nj->ni", rotations[b], q) + origin[b]
        # Penalize jumps between consecutive corrections more than overall movement.
        # Rotation gets twice the weight since 1 radian moves a point at 2 m by
        # roughly 2 m in the small-angle approximation.
        step = change[adjacent] - change[adjacent - 1]
        return np.concatenate(((left-right).ravel(), (step * [6, 6, 6, 12, 12, 12]).ravel(),
                               (change[1:] * [.5, .5, .5, 1, 1, 1]).ravel()))

    # Reduce the influence of bad matches above 15 mm. The solver is allowed
    # a fixed budget of 25 evaluations, so check the actual improvement below.
    result = least_squares(residual, np.zeros(6*(count-1)),
                           jac_sparsity=dependencies(count, a, b, adjacent),
                           loss="soft_l1", f_scale=.015, max_nfev=25)
    change, origin, rotations = unpack(result.x)
    distance = np.linalg.norm(change[:, :3], axis=1)
    angle = np.rad2deg(np.linalg.norm(change[:, 3:], axis=1))
    if distance.max() > .25 or angle.max() > 8:
        raise ValueError("Large correction requested. Check the initial alignment")
    updated = poses.copy()
    updated[:, :, :3] = rotations @ poses[:, :, :3]
    updated[:, :, 3] = origin

    def median(x):
        delta = residual(x)[:3*len(a)].reshape(-1, 3)
        return float(np.median(np.linalg.norm(delta, axis=1)))

    before, after = median(np.zeros_like(result.x)), median(result.x)
    if not np.isfinite(after) or after >= before:
        raise ValueError("No improvement in matched features. Keep the original poses")
    return updated, dict(matches=len(a), before_m=before, after_m=after,
                         max_shift_m=float(distance.max()), max_degrees=float(angle.max()),
                         evaluations=result.nfev, converged=result.success)


def save_poses(source, output, frames, updated, stats):
    """Write a new aligned dataset. Raw depth, photos and timestamps stay unchanged."""
    output.mkdir()
    with (source / "refined.room").open("rb") as original, (output / "refined.room").open("xb") as dest:
        dest.write(original.read(44))
        for frame, pose in zip(frames, updated, strict=True):
            row = frame.copy()
            row["pose"] = pose
            dest.write(row.tobytes())
    shutil.copyfile(source / "frames.csv", output / "frames.csv")
    for i in range(len(frames)):
        name = f"color_{i}.png"
        shutil.copyfile(source / name, output / name)
    report = json.loads((source / "alignment.json").read_text())
    # The transforms in scans describe the initial placement before refinement.
    report["pose_refinement"] = stats
    (output / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def refine(source, output):
    starts, groups = inputs(source)
    frames, lens = read_scan(source / "refined.room")
    matches = cross_matches(source, frames, lens, starts, groups["build"])
    poses, stats = refine_poses(frames["pose"], starts, matches)
    save_poses(source, output, frames, poses, stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Multi-scan model folder from color_room.py")
    parser.add_argument("output", type=Path, help="New folder for the corrected model")
    parser.add_argument("--poses-only", action="store_true", help="Skip the median-filtered photo viewer")
    args = parser.parse_args()
    try:
        print("Alignment", refine(args.source, args.output), flush=True)
        if not args.poses_only:
            starts, _ = inputs(args.output)
            rebuild(args.output, starts, "median_photos", args.output)
            print("Viewer", args.output / "viewer.html")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
