"""Optional manual planar repair on a copy of an aligned RGB-D scan."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from surface_view import camera_path


def fit_patch(mm, corners, lens):
    """Return points on the marked plane in the reference camera's coordinates."""
    h, w = mm.shape
    fx, fy, cx, cy = lens
    quad = np.asarray(corners).reshape(4, 2)
    if (np.any(quad < 0) or np.any(quad >= [w, h]) or
            not cv2.isContourConvex(quad.astype(np.int32))):
        raise ValueError("Mark four corners in order around one flat surface")
    mask = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), quad.astype(np.int32), 1)
    y, x = np.nonzero(mask)
    z = mm[y, x] * .001
    valid = (z >= .36) & (z <= 4)
    if valid.sum() < max(100, .25 * len(z)):
        raise ValueError("Too few measured depths to fit this patch")

    # A point at depth z is z * ray. On a plane n dot point = 1,
    # so n dot ray = 1/z. Cauchy loss limits the effect of bad stereo matches.
    rays = np.column_stack(((x-cx)/fx, (cy-y)/fy, np.ones(len(x))))
    a, b = rays[valid], 1/z[valid]
    fit = least_squares(lambda n: a @ n - b, [0, 0, np.median(b)],
                        loss="cauchy", f_scale=.025)
    inverse = rays @ fit.x
    if not fit.success or not np.all((inverse >= .25) & (inverse <= 1/.36)):
        raise ValueError("Plane falls outside the supported depth range")
    depth = 1/inverse
    agrees = valid & (np.abs(z-depth) <= .045)
    if agrees.sum() < .55 * valid.sum() or np.linalg.matrix_rank(rays[agrees]) < 3:
        raise ValueError("Depth measurements do not support a single plane")
    return rays * depth[:, None]


def project_patch(world, pose, lens, measured):
    """Check agreement against independent measurements before changing a view."""
    h, w = measured.shape
    fx, fy, cx, cy = lens
    points = (world - pose[:, 3]) @ pose[:, :3]
    x, y, z = points[(points[:, 2] >= .36) & (points[:, 2] <= 4)].T
    u = np.rint(cx + fx*x/z).astype(int)
    v = np.rint(cy - fy*y/z).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    # Several reference pixels can land on the same target pixel. Count it once.
    slots, first = np.unique(v[inside]*w + u[inside], return_index=True)
    prediction = np.rint(z[inside][first] * 1000).astype(np.int32)
    observed = measured.ravel()[slots]
    valid = (observed >= 360) & (observed <= 4000)
    agrees = valid & (np.abs(observed - prediction) <= 45)
    if agrees.sum() < max(100, .4 * valid.sum(), .05 * len(slots)):
        return None
    return slots, prediction


def patch_scan(measured, source, output, view, corners):
    """Fit on raw depth, even when source has already had small holes filled."""
    path = camera_path(measured)
    poses = np.asarray(path["poses"]).reshape(-1, 3, 4)
    index = view - 1  # Match the viewer's numbering.
    if not 0 <= index < len(poses):
        raise ValueError("Patch view is outside this scan")
    shape = path["height"], path["width"]
    if shape[0] * shape[1] > 1280*800:
        raise ValueError("Flat patches support up to 1,024,000 pixels")
    frames = np.memmap(measured, mode="r", offset=44,
                       dtype=[("header", "u1", 104), ("depth", "<u2", shape)])
    if source != measured:
        with source.open("rb") as completed, measured.open("rb") as original:
            if completed.read(44) != original.read(44) or source.stat().st_size != measured.stat().st_size:
                raise ValueError("Mismatched scan header or length")
        other = np.memmap(source, mode="r", offset=44, dtype=frames.dtype)
        if not np.array_equal(frames["header"], other["header"]):
            raise ValueError("Mismatched frame metadata")
    local = fit_patch(frames[index]["depth"], corners, path["lens"])
    world = local @ poses[index, :, :3].T + poses[index, :, 3]
    patches = {}
    for i in range(max(0, index-2), min(len(poses), index+3)):
        patch = project_patch(world, poses[i], path["lens"], frames[i]["depth"])
        if patch is not None:
            patches[i] = patch
    if index not in patches or len(patches) < 2:
        raise ValueError("No second view confirms this patch")

    # Only the new file gets estimates. Preserve nearer surfaces such as handles.
    with source.open("rb") as src, output.open("xb") as dest:
        dest.write(src.read(44))
        for i in range(len(poses)):
            dest.write(src.read(104))
            mm = np.fromfile(src, "<u2", shape[0]*shape[1])
            if i in patches:
                slots, prediction = patches[i]
                old = mm[slots]
                replace = (old == 0) | (old > prediction + 45)
                mm[slots[replace]] = prediction[replace]
            dest.write(mm.tobytes())
    return [i+1 for i in patches]
