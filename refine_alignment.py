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
from plane_completion import complete_planes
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


def dependencies(count, a, b, adjacent, components=3):
    """Mark which pose variables affect each error so SciPy can skip unrelated work."""
    ids = np.arange(6*count).reshape(count, 6)

    def pattern(cols):
        rows = np.repeat(np.arange(len(cols)), cols.shape[1])
        return csr_matrix((np.ones(cols.size), (rows, cols.ravel())), shape=(len(cols), 6*count))

    matches = np.hstack((ids[a], ids[b])).repeat(components, axis=0)
    steps = np.column_stack((ids[adjacent].ravel(), ids[adjacent-1].ravel()))
    prior = ids[1:].reshape(-1, 1)
    return vstack([pattern(matches), pattern(steps), pattern(prior)], format="csr")[:, 6:]


def project_pixels(offsets, rotations, lens):
    """Project world offsets with camera-to-world rotations transposed. Image Y points down."""
    fx, fy, cx, cy = lens
    x, y, z = np.einsum("nji,nj->ni", rotations, offsets).T
    # Keep trial steps finite. Reject matches behind the cameras before fitting.
    forward = np.maximum(z, .05)
    return np.column_stack((cx + fx*x/forward, cy - fy*y/forward)), z


def refine_poses(poses, starts, rows, *, lens=None, max_evaluations=25):
    """Fit per-view corrections, keeping each sweep continuous and view zero fixed."""
    if max_evaluations < 1:
        raise ValueError("The evaluation limit must be positive")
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
    pixels = lens is not None
    components = 4 if pixels else 3
    if pixels:
        # Recover the original SIFT pixels from each observation's OWN camera.
        # These targets stay fixed throughout optimization.
        ra, rb = poses[a, :, :3], poses[b, :, :3]
        uv_a, za = project_pixels(p, ra, lens)
        uv_b, zb = project_pixels(q, rb, lens)
        pred_b, ab = project_pixels(rows[:, 2:5] - centers[b], rb, lens)
        pred_a, ba = project_pixels(rows[:, 5:] - centers[a], ra, lens)
        valid = (np.minimum.reduce([za, zb, ab, ba]) > .25)
        valid &= np.linalg.norm(pred_b - uv_b, axis=1) < 25
        valid &= np.linalg.norm(pred_a - uv_a, axis=1) < 25
        a, b, p, q, uv_a, uv_b = (v[valid] for v in (a, b, p, q, uv_a, uv_b))
        if len(a) < 24:
            raise ValueError("Not enough valid pixel matches")

    def unpack(x):
        change = np.vstack((np.zeros(6), x.reshape(-1, 6)))
        rotations = Rotation.from_rotvec(change[:, 3:]).as_matrix()
        return change, centers + change[:, :3], rotations

    def feature_errors(origin, rotations):
        # Rotate each measured point around its own camera, then move the camera.
        # The actual stored depths never change during this fit.
        left = np.einsum("nij,nj->ni", rotations[a], p) + origin[a]
        right = np.einsum("nij,nj->ni", rotations[b], q) + origin[b]
        if not pixels:
            return left - right, None
        cameras = rotations @ poses[:, :, :3]
        in_b, depth_b = project_pixels(left - origin[b], cameras[b], lens)
        in_a, depth_a = project_pixels(right - origin[a], cameras[a], lens)
        return np.column_stack((in_b - uv_b, in_a - uv_a)), np.minimum(depth_a, depth_b)

    # Convert the motion penalties to approximate pixels at 2 m.
    scale = (lens[0] + lens[1]) / 4 if pixels else 1.

    def residual(x):
        change, origin, rotations = unpack(x)
        errors, _ = feature_errors(origin, rotations)
        # Penalize jumps between consecutive corrections more than overall movement.
        # Rotation gets twice the weight since 1 radian moves a point at 2 m by
        # roughly 2 m in the small-angle approximation.
        step = change[adjacent] - change[adjacent - 1]
        return np.concatenate((errors.ravel(), (scale * step * [6, 6, 6, 12, 12, 12]).ravel(),
                               (scale * change[1:] * [.5, .5, .5, 1, 1, 1]).ravel()))

    # Reduce the influence of bad matches above 15 mm or 2 pixels. The solver
    # can hit its evaluation limit, so check the actual improvement below.
    result = least_squares(residual, np.zeros(6*(count-1)),
                           jac_sparsity=dependencies(count, a, b, adjacent, components),
                           loss="soft_l1", f_scale=2. if pixels else .015, max_nfev=max_evaluations)
    change, origin, rotations = unpack(result.x)
    distance = np.linalg.norm(change[:, :3], axis=1)
    angle = np.rad2deg(np.linalg.norm(change[:, 3:], axis=1))
    if distance.max() > .25 or angle.max() > 8:
        raise ValueError("Large correction requested. Check the initial alignment")
    updated = poses.copy()
    updated[:, :, :3] = rotations @ poses[:, :, :3]
    updated[:, :, 3] = origin

    def median(x):
        _, origin, rotations = unpack(x)
        errors, depth = feature_errors(origin, rotations)
        if pixels and np.any(depth <= .05):
            raise ValueError("Correction places matched points behind a camera")
        delta = errors.reshape(-1, 2 if pixels else 3)
        return float(np.median(np.linalg.norm(delta, axis=1)))

    before, after = median(np.zeros_like(result.x)), median(result.x)
    if not np.isfinite(after) or after >= before:
        raise ValueError("No improvement in matched features. Keep the original poses")
    stats = dict(matches=len(a), max_shift_m=float(distance.max()), max_degrees=float(angle.max()),
                 evaluations=result.nfev, max_evaluations=max_evaluations,
                 converged=result.success, termination=result.message)
    if pixels:
        stats.update(before_px=before, after_px=after)
    else:
        stats.update(before_m=before, after_m=after)
    return updated, stats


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
    report["reprojection" if "before_px" in stats else "pose_refinement"] = stats
    (output / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def refine(source, output, *, reprojection=False, max_evaluations=25):
    starts, groups = inputs(source)
    frames, lens = read_scan(source / "refined.room")
    matches = cross_matches(source, frames, lens, starts, groups["build"])
    poses, stats = refine_poses(frames["pose"], starts, matches, lens=lens if reprojection else None,
                                max_evaluations=max_evaluations)
    save_poses(source, output, frames, poses, stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Multi-scan model folder from color_room.py")
    parser.add_argument("output", type=Path, help="New folder for the corrected model")
    parser.add_argument("--reprojection", action="store_true",
                        help="Refine already aligned poses in pixels and use extended depth filling and blending")
    parser.add_argument("--poses-only", action="store_true", help="Skip rebuilding the viewer")
    parser.add_argument("--max-evaluations", type=int, default=25,
                        help="Maximum solver evaluations, with early stopping on convergence (default 25)")
    parser.add_argument("--fine", action="store_true", help="Fuse 1 cm voxels instead of 2 cm")
    parser.add_argument("--texture-views", type=int, help="Select this many evenly spaced texture photos")
    parser.add_argument("--table-mib", type=int, default=80,
                        help="Memory budget per texture score table in MiB. Several tables coexist")
    args = parser.parse_args()
    if args.max_evaluations < 1:
        parser.error("--max-evaluations must be positive")
    if args.table_mib < 1 or (args.texture_views is not None and args.texture_views < 1):
        parser.error("Texture options must be positive")
    try:
        print("Alignment", refine(args.source, args.output, reprojection=args.reprojection,
                                  max_evaluations=args.max_evaluations), flush=True)
        if not args.poses_only:
            starts, _ = inputs(args.output)
            if args.reprojection:
                complete_planes(args.output / "refined.room", args.output, args.output / "planes.room",
                                starts, fill_mode="extended")
            mode = "blend_photos" if args.reprojection else "median_photos"
            rebuild(args.output, starts, mode, args.output, fine=args.fine,
                    texture_views=args.texture_views, table_mib=args.table_mib)
            print("Viewer", args.output / "viewer.html")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
