"""Estimate missing depth on smooth image regions supported by multiple RGB-D views."""
from functools import lru_cache

import cv2
import numpy as np

from depth_completion import _anchors, fill_depth
from multi_scan import read_scan
from room_texture import project


def regions(photo):
    # Image edges suggest boundaries. Measured depth still has to support a plane.
    blurred = cv2.GaussianBlur(photo, (7, 7), 1.6)
    edges = cv2.Canny(blurred, 18, 38, L2gradient=True)
    mask = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(255-mask, connectivity=4)
    for k in range(1, count):
        _, _, w, h, area = stats[k]
        if area >= 1800 and min(w, h) >= 32 and area >= .23*w*h:
            yield labels == k


def fit_plane(rays, depths):
    # A plane intersects each camera ray at z = 1 / (ray dot normal).
    # RANSAC votes in inverse depth, where stereo error is more uniform.
    if len(depths) < 45:
        return None
    # Widely spaced, non-collinear triples give better depth predictions.
    rng = np.random.default_rng(4)
    ids = rng.integers(len(depths), size=(400, 3))
    ids = ids[np.abs(np.linalg.det(rays[ids])) > .003]
    if not len(ids):
        return None
    inverse = 1 / depths
    models = np.linalg.solve(rays[ids], inverse[ids, None]).squeeze(-1)
    models = models[np.linalg.norm(models, axis=1) < 2.5*np.median(inverse)]
    if not len(models):
        return None
    step = max(1, len(depths)//800)
    errors = rays[::step] @ models.T - inverse[::step, None]
    model = models[np.argmax(np.maximum(0, 1-(errors/.022)**2).sum(axis=0))]
    for _ in range(3):
        ok = np.abs(rays @ model - inverse) < .025
        if ok.sum() < 45:
            return None
        model, _, rank, _ = np.linalg.lstsq(rays[ok], inverse[ok], rcond=None)
        if rank < 3:
            return None
    return model


def world_samples(frame, lens):
    """One robust measured point per supported 4 x 4 cell."""
    fx, fy, cx, cy = lens
    mm = frame["mm"]
    depth, _ = _anchors(np.where((mm >= 450) & (mm <= 4000), mm, 0))
    v, u = np.nonzero(depth)
    z = depth[v, u]
    local = np.column_stack(((4*u+1.5-cx)*z/fx, (cy-4*v-1.5)*z/fy, z))
    pose = frame["pose"]
    return local @ pose[:, :3].T + pose[:, 3]


def samples(cloud, neighbors, frame, lens):
    """Project nearby measurements into this view, retaining the source view ID."""
    h, w = frame["mm"].shape
    rows = []
    for j in neighbors:
        u, v, z = project(cloud(j), frame["pose"], lens).T
        u, v = np.rint(u), np.rint(v)
        valid = (z >= .45) & (z <= 4) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        rows.append(np.column_stack((u[valid], v[valid], z[valid], np.full(valid.sum(), j))))
    return np.vstack(rows)


def planes(mm, photo, rays, points, index):
    u, v = points[:, :2].astype(int).T
    for mask in regions(photo):
        inside = mask[v, u]
        if inside.sum() < 100:
            continue
        x, y = u[inside], v[inside]
        z, views = points[inside, 2:].T
        observed = mm[mask]
        if np.mean((observed >= 450) & (observed <= 4000)) < .13:
            continue
        model = fit_plane(rays[y, x], z)
        if model is None:
            continue
        agree = np.abs(rays[y, x] @ model - 1/z) < .03
        # Require support from the reference and at least one other view.
        _, counts = np.unique(views[agree], return_counts=True)
        own = views == index
        if ((counts >= 20).sum() < 2 or agree.mean() < .34 or
                (agree & own).sum() < max(20, .28*own.sum())):
            continue
        # Only interpolate near actual inliers and inside the image region.
        support = np.zeros_like(mm, np.uint8)
        support[y[agree], x[agree]] = 1
        near = cv2.distanceTransform(1-support, cv2.DIST_L2, 5) < 60
        # Limit unreliable extrapolation to surrounding samples.
        hull = cv2.convexHull(np.column_stack((x[agree], y[agree])).astype(np.int32))
        bounded = cv2.fillConvexPoly(np.zeros_like(support), hull, 1)
        near &= cv2.dilate(bounded, np.ones((21, 21), np.uint8)) > 0
        if (mask & near).sum() < .6*mask.sum():
            continue
        yield near & mask, model, agree.mean()


def apply_plane(mask, model, quality, rays, pose, target, lens, mm, result, priority):
    # A point on our plane is ray / (model dot ray). Rotate and translate
    # that point into the destination camera before projecting to pixels.
    fx, fy, cx, cy = lens
    k = np.array([[fx, 0, cx], [0, -fy, cy], [0., 0., 1.]])
    rotation = target[:, :3].T @ pose[:, :3]
    offset = target[:, :3].T @ (pose[:, 3] - target[:, 3])
    # This homography transfers the mask without leaving gaps between pixels.
    transform = rotation + np.outer(offset, model)
    if np.linalg.det(transform) < .1:
        return
    h, w = mm.shape
    image = cv2.warpPerspective(mask.astype(np.uint8), k @ transform @ np.linalg.inv(k),
                               (w, h), flags=cv2.INTER_NEAREST)
    y, x = np.nonzero(image)
    if len(y) < 500:
        return
    # The plane normal transforms by the inverse transpose.
    prediction = 1000 / np.maximum(.1, rays[y, x] @ np.linalg.solve(transform.T, model))
    old = mm[y, x].astype(float)
    valid = (prediction >= 450) & (prediction <= 4000)
    observed = (old >= 450) & (old <= 4000)
    agrees = valid & observed & (np.abs(old - prediction) <= 30 + .025*prediction)
    if agrees.sum() < max(80, .25*observed.sum(), .04*len(y)):
        return
    # Prefer a broad, well-supported plane. Protect foreground edges and real
    # openings: a distant reading needs local support for the proposed surface.
    support = np.zeros_like(mm, np.uint8)
    support[y[agrees], x[agrees]] = 1
    local = cv2.boxFilter(support, cv2.CV_32F, (25, 25), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)[y, x]
    score = quality * np.sqrt(mask.sum())
    replace = (old == 0) | agrees | ((old > prediction) & (local >= 40))
    foreground = (old > 0) & (old < prediction - 45)
    use = valid & replace & ~foreground & (score > priority[y, x])
    result[y[use], x[use]] = np.rint(prediction[use]).astype(np.uint16)
    priority[y[use], x[use]] = score


def complete_planes(measured, photos, dest, starts=None, fill_mode="wide"):
    """Stream a separate estimate. Only original measurements can confirm planes."""
    frames, lens = read_scan(measured)
    h, w = frames["mm"].shape[1:]
    if h % 4 or w % 4 or h*w > 1280*800:
        raise ValueError("Plane completion needs multiples of 4 and at most 1,024,000 pixels")
    fx, fy, cx, cy = lens
    y, x = np.indices((h, w))
    rays = np.stack(((x-cx)/fx, (cy-y)/fy, np.ones_like(x)), axis=-1)

    @lru_cache(maxsize=5)
    def cloud(i):
        return world_samples(frames[i], lens)

    # At most five views can be affected at a time. Start a new window at
    # each scan boundary because the camera may have jumped across the room.
    boundaries = list(starts or [0]) + [len(frames)]
    if boundaries[0] != 0 or any(np.diff(boundaries) <= 0):
        raise ValueError("Invalid scan boundaries")
    with dest.open("xb") as out, measured.open("rb") as src:
        out.write(src.read(44))
        for start, stop in zip(boundaries, boundaries[1:]):
            pending = {}
            for i in range(start, stop + 2):
                if i < stop:
                    neighbors = range(max(start, i-2), min(stop, i+3))
                    for j in neighbors:
                        if j not in pending:
                            photo = cv2.imread(str(photos / f"color_{j}.png"))
                            result = fill_depth(frames[j]["mm"], photo, fill_mode)
                            pending[j] = photo, result, np.zeros((h, w), np.float32)
                    points = samples(cloud, neighbors, frames[i], lens)
                    for patch in planes(frames[i]["mm"], pending[i][0], rays, points, i):
                        for j in neighbors:
                            _, result, priority = pending[j]
                            apply_plane(*patch, rays, frames[i]["pose"], frames[j]["pose"],
                                        lens, frames[j]["mm"], result, priority)
                if i >= start + 2:
                    _, result, _ = pending.pop(i-2)
                    out.write(src.read(104))
                    src.seek(2*h*w, 1)
                    out.write(result.tobytes())
