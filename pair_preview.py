"""Preview two overlapping, stationary RGB-D snapshots in the first camera's coordinates."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from color_preview import build_surface
from stationary import read_clip
from surface_view import read_obj, registered_colors, write_viewer


def snapshot(folder):
    frames, (fx, fy, cx, cy) = read_clip(folder / "depth.atlas")
    with Image.open(folder / "color.png") as image:
        gray = np.asarray(image.convert("L"))
    if gray.shape != frames.shape[1:]:
        raise ValueError("Depth and color must use the same pixel grid")
    valid = (frames >= .45) & (frames <= 3.5)
    depth = np.ma.median(np.ma.array(frames, mask=~valid), axis=0).filled(0)
    depth[valid.sum(axis=0) < 3] = 0
    lens = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    return gray, depth, lens


def matches(moving, reference):
    # SIFT can recognize a detail even if the second camera was rolled.
    sift = cv2.SIFT_create(contrastThreshold=.01)
    a, u = sift.detectAndCompute(moving, None)
    b, v = sift.detectAndCompute(reference, None)
    if u is None or v is None or len(v) < 2:
        raise ValueError("Too few distinctive image details")
    candidates = cv2.BFMatcher().knnMatch(u, v, k=2)
    good = [x for x, y in candidates if x.distance < .8 * y.distance]
    # Multiple orientations of one feature should still get only one vote.
    source, target = set(), set()
    pairs = []
    for match in sorted(good, key=lambda m: m.distance):
        p, q = a[match.queryIdx].pt, b[match.trainIdx].pt
        if p not in source and q not in target:
            pairs.append((p, q))
            source.add(p)
            target.add(q)
    if len(pairs) < 12:
        raise ValueError("Too few distinct matches between views")
    return np.asarray(pairs).transpose(1, 0, 2)


def estimate_pose(moving, reference):
    image, depth, lens = moving
    target, _, k = reference
    p, q = matches(image, target)
    x, y = np.rint(p).astype(int).T
    inside = (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
    p, q = p[inside], q[inside]
    z = depth[y[inside], x[inside]]
    keep = z > 0
    if keep.sum() < 12:
        raise ValueError("Too few matches with measured depth")
    # Lift moving pixels into 3D. The first camera only needs to see their 2D locations.
    rays = np.column_stack([p, np.ones(len(p))]) @ np.linalg.inv(lens).T
    points, pixels = rays[keep] * z[keep, None], q[keep]
    ok, r, t, ids = cv2.solvePnPRansac(points, pixels, k, None, iterationsCount=2000,
                                      reprojectionError=4.)
    if not ok or ids is None or len(ids) < max(12, .25 * len(points)):
        raise ValueError("No reliable shared camera pose")
    ids = ids.ravel()
    if np.any(np.ptp(pixels[ids], axis=0) < .2 * np.array(target.shape[::-1])):
        raise ValueError("Matches are concentrated in too small a region")
    rotation = cv2.Rodrigues(r)[0]
    if np.any((points[ids] @ rotation.T + t.ravel())[:, 2] <= 0):
        raise ValueError("Matched features behind reference camera")
    projected = cv2.projectPoints(points[ids], r, t, k, None)[0][:, 0]
    error = np.median(np.linalg.norm(projected - pixels[ids], axis=1))
    if not np.isfinite(error) or error > 2:
        raise ValueError("Inconsistent reprojection of shared details")
    print(f"{len(ids)}/{len(points)} matches agree, median reprojection error {error:.2f} pixels")
    # OpenCV uses Y down and Z forward. Our exported meshes flip both axes.
    flip = np.diag([1., -1., -1.])
    return flip @ rotation @ flip, flip @ t.ravel()


def combine(first, second, rotation, translation, lens, shape):
    """Keep the first mesh and supplement gaps without welding the two meshes."""
    p, n, faces, rgb = first
    q, normals, extra, colors = second
    q = q @ rotation.T + translation
    normals = normals @ rotation.T

    def pixels(xyz):
        uv = (xyz * [1, -1, -1]) @ lens.T
        return np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T

    # Both meshes come from a depth image grid with roughly one vertex per pixel.
    occupied = np.zeros(shape, bool)
    x, y = pixels(p)
    occupied[y, x] = True
    in_front = q[:, 2] < -.05
    x, y = pixels(q[in_front])
    inside = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    # Keep new areas beyond the first image too. At seams, two out of three
    # vertices must contribute new pixels, and all must be in front of the camera.
    new = in_front.copy()
    new[np.flatnonzero(in_front)[inside]] = ~occupied[y[inside], x[inside]]
    extra = extra[in_front[extra].all(axis=1) & (new[extra].sum(axis=1) >= 2)]
    if not len(extra):
        raise ValueError("No additional surfaces visible from this pair")
    used, indices = np.unique(extra, return_inverse=True)
    combined = (np.vstack([p, q[used]]).astype("<f4"),
                np.vstack([n, normals[used]]).astype("<f4"),
                np.vstack([faces, indices.reshape(-1, 3) + len(p)]).astype("<u4"))
    return combined, np.vstack([rgb, colors[used]])


def preview(reference, moving, output, *, fill_small_gaps=False):
    if output.exists() or output.suffix.lower() != ".html":
        raise ValueError("Choose a new .html file")
    anchor = snapshot(reference)
    rotation, translation = estimate_pose(snapshot(moving), anchor)
    with tempfile.TemporaryDirectory() as temp:
        surfaces = []
        for i, folder in enumerate((reference, moving)):
            obj = Path(temp) / f"view{i}.obj"
            build_surface(folder, obj, adaptive_edges=True, adaptive_consensus=True,
                          adaptive_neighbors=True, fill_small_gaps=fill_small_gaps)
            mesh = read_obj(obj)
            rgb = registered_colors(mesh[0], folder / "color.png", folder / "depth.atlas")
            surfaces.append((*mesh, rgb))
    first, second = surfaces
    mesh, rgb = combine(first, second, rotation, translation, anchor[2], anchor[0].shape)
    write_viewer(mesh, output, colors=rgb, first_counts=(len(first[0]), len(first[2])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("moving", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fill-small-gaps", action="store_true",
                        help="Interpolate short depth gaps in each view before combining")
    args = parser.parse_args()
    try:
        preview(args.reference, args.moving, args.output, fill_small_gaps=args.fill_small_gaps)
    except (ValueError, OSError, subprocess.CalledProcessError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
