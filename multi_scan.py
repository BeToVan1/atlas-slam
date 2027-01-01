"""Register separately refined RGB-D scans using measured 3D feature matches."""
import csv
from dataclasses import dataclass
from itertools import combinations
import json
import shutil
import struct

import cv2
import numpy as np

from surface_view import camera_path

INLIER_DISTANCE_M = .06
MIN_INLIERS = 24


def read_scan(path):
    info = camera_path(path)
    shape = (info["height"], info["width"])
    dtype = [("sequence", "<u8"), ("pose", "<f8", (3, 4)), ("mm", "<u2", shape)]
    return np.memmap(path, dtype=dtype, mode="r", offset=44), info["lens"]


def features(folder, frames, lens, indices=None):
    """Lift distinctive pixels into the local coordinates of this recording."""
    fx, fy, cx, cy = lens
    sift = cv2.SIFT_create(nfeatures=1100, contrastThreshold=.02)
    contrast = cv2.createCLAHE(clipLimit=2.)
    views = {}
    # Bound the matching work for long sweeps. Fusion still gets every frame.
    if indices is None:
        indices = np.linspace(0, len(frames)-1, min(40, len(frames)), dtype=int)
    for i in indices:
        photo = cv2.imread(str(folder / f"color_{i}.png"), cv2.IMREAD_GRAYSCALE)
        mm = frames[i]["mm"]
        if photo is None or photo.shape != mm.shape:
            raise ValueError(f"Missing or misaligned photo {i} in {folder}")
        keys, desc = sift.detectAndCompute(contrast.apply(photo), None)
        if desc is None:
            continue
        uv = np.array([k.pt for k in keys])
        # SIFT can report multiple orientations at the same pixel.
        _, ids = np.unique(uv.round(), axis=0, return_index=True)
        x, y = uv[ids].round().astype(int).T
        patches = np.lib.stride_tricks.sliding_window_view(np.pad(mm, 2), (5, 5))[y, x]
        valid = (patches >= 360) & (patches <= 4000)
        keep = valid.sum(axis=(1, 2)) >= 5
        if keep.sum() < 8:
            continue
        z = .001 * np.nanmedian(np.where(valid, patches, np.nan)[keep], axis=(1, 2))
        ids = ids[keep]
        u, v = uv[ids].T
        camera = np.column_stack(((u-cx)*z/fx, (cy-v)*z/fy, z))
        pose = frames[i]["pose"]
        points = camera @ pose[:, :3].T + pose[:, 3]
        # RootSIFT reduces the influence of a few very strong gradients.
        d = desc[ids]
        views[i] = np.sqrt(d / np.maximum(1, d.sum(axis=1, keepdims=True))), points
    return views


def correspondences(first, second):
    """Return (view A, view B, XYZ in A, XYZ in B) for mutual matches."""
    matcher = cv2.BFMatcher()
    rows = []
    for i, (a, p) in first.items():
        for j, (b, q) in second.items():
            forward = [(m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(a, b, k=2)
                       if m.distance < .82*n.distance]
            if len(forward) < 6:
                continue
            reverse = {(m.trainIdx, m.queryIdx) for m, n in matcher.knnMatch(b, a, k=2)
                       if m.distance < .82*n.distance}
            pairs = [pair for pair in forward if pair in reverse]
            if len(pairs) >= 6:
                rows.extend((i, j, *p[x], *q[y]) for x, y in pairs)
    return np.asarray(rows, dtype=float).reshape(-1, 8)


def rigid(source, target):
    """Least squares rotation and translation, with no resizing or reflection."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = b - rotation @ a
    return transform


@dataclass
class Match:
    transform: np.ndarray  # second scan into the first
    inliers: int
    rmse: float
    views: tuple


def register(rows):
    """RANSAC with a 6 cm tolerance for stereo noise and residual pose error."""
    if len(rows) < MIN_INLIERS:
        return None
    target, source = rows[:, 2:5], rows[:, 5:8]

    def errors(transform):
        return np.linalg.norm(source @ transform[:3, :3].T + transform[:3, 3] - target, axis=1)

    rng = np.random.default_rng(0)
    best = 0
    keep = np.zeros(len(rows), dtype=bool)
    # A random triple proposes a pose. Give close matches more influence.
    for _ in range(1000):
        ids = rng.choice(len(rows), 3, replace=False)
        distances = errors(rigid(source[ids], target[ids]))
        score = np.maximum(0, 1 - (distances/INLIER_DISTANCE_M)**2).sum()
        if score > best:
            best = score
            keep = distances < INLIER_DISTANCE_M
    # Refit to the agreeing points, updating membership after each fit.
    for _ in range(3):
        if keep.sum() < 12:
            return None
        transform = rigid(source[keep], target[keep])
        distances = errors(transform)
        keep = distances < INLIER_DISTANCE_M

    # Require five agreeing features in each of at least two views per scan.
    views = tuple(int((np.unique(rows[keep, k], return_counts=True)[1] >= 5).sum())
                  for k in (0, 1))
    points = source[keep]
    if len(points) < max(MIN_INLIERS, .2*len(rows)) or min(views) < 2:
        return None
    # Repeated sightings of just a few points or a single line are unreliable.
    if len(np.unique(np.floor(points/.05), axis=0)) < 10:
        return None
    spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False) / np.sqrt(len(points))
    if spread[1] < .05:
        return None
    return Match(transform, len(points), float(np.sqrt(np.mean(distances[keep]**2))), views)


def place_scans(folders, matches):
    """Grow a maximum-support tree from scan zero. Each pose maps into its space."""
    poses = {0: np.eye(4)}
    parents = {0: None}
    while len(poses) < len(folders):
        crossing = [(i, j) for i, j in matches if (i in poses) != (j in poses)]
        if not crossing:
            names = ", ".join(f.name for i, f in enumerate(folders) if i not in poses)
            raise ValueError(f"Insufficient overlap for {names}. Include a scan sharing "
                             "several textured views with both areas.")
        i, j = max(crossing, key=lambda pair: matches[pair].inliers)
        step = matches[i, j].transform
        if j in poses:
            i, j = j, i
            step = np.linalg.inv(step)
        poses[j] = poses[i] @ step
        parents[j] = i
    return poses, parents


def write_combined(output, folders, scans, poses):
    """Write new poses and synchronized indices while preserving measured depths."""
    frames, lens = scans[0]
    height, width = frames["mm"].shape[1:]
    with (output / "refined.room").open("xb") as data, (output / "frames.csv").open(
            "x", newline="") as index:
        data.write(struct.pack("<4sii4d", b"ATR1", width, height, *lens))
        writer = csv.writer(index)
        writer.writerow(["room_index", "depth_sequence", "depth_us", "color_us", "color_file"])
        starts = []
        count = 0
        for i, (folder, (frames, _)) in enumerate(zip(folders, scans)):
            starts.append(count)
            with (folder / "frames.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            if len(rows) != len(frames):
                raise ValueError(f"Unexpected frame count in {folder}")
            for j, (row, frame) in enumerate(zip(rows, frames)):
                old = f"color_{j}.png"
                if (row["room_index"] != str(j) or row["color_file"] != old or
                        row["depth_sequence"] != str(frame["sequence"])):
                    raise ValueError(f"Frame index mismatch in {folder}")
                pose = np.eye(4)
                pose[:3] = frame["pose"]
                world = poses[i] @ pose
                data.write(struct.pack("<Q12d", count+1, *world[:3].ravel()))
                data.write(frame["mm"].tobytes())
                name = f"color_{count}.png"
                shutil.copyfile(folder / old, output / name)
                writer.writerow([count, count+1, row["depth_us"], row["color_us"], name])
                count += 1
    return starts


def combine(folders, refined, output):
    scans = [read_scan(path) for path in refined]
    first, lens = scans[0]
    if any(s.dtype != first.dtype or k != lens for s, k in scans):
        raise ValueError("All scans must have the same resolution and camera calibration")
    views = [features(folder, *scan) for folder, scan in zip(folders, scans)]
    matches = {}
    pairs = []
    for i, j in combinations(range(len(scans)), 2):
        rows = correspondences(views[i], views[j])
        match = register(rows)
        pair = dict(scans=[i, j], candidates=len(rows), accepted=match is not None)
        if match:
            matches[i, j] = match
            pair.update(inliers=match.inliers, supported_views=match.views, rmse_m=match.rmse)
        pairs.append(pair)
        print(f"{folders[i].name} + {folders[j].name}:",
              f"{match.inliers}/{len(rows)} inliers" if match else "insufficient agreement",
              flush=True)
    poses, parents = place_scans(folders, matches)
    starts = write_combined(output, folders, scans, poses)
    sources = [dict(folder=f.name, start=starts[i], count=len(scans[i][0]),
                    parent=parents[i], to_reference=poses[i].tolist())
               for i, f in enumerate(folders)]
    (output / "alignment.json").write_text(json.dumps(dict(scans=sources, pairs=pairs), indent=2))
    return starts
