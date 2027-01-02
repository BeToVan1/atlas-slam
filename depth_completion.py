"""Optional offline depth completion for aligned RGB-D frames (OpenCV + SciPy)."""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from surface_view import camera_path


def _anchors(mm):
    """One depth in meters and a confidence weight per 4 x 4 cell."""
    h, w = mm.shape[0] // 4, mm.shape[1] // 4
    samples = mm.reshape(h, 4, w, 4).transpose(0, 2, 1, 3).reshape(h, w, 16).astype(float)
    count = (samples > 0).sum(axis=2)
    samples[samples == 0] = 100_000  # Sort missing samples last.
    median = np.take_along_axis(np.sort(samples, axis=2), (count // 2)[:, :, None], axis=2)[:, :, 0]
    support = (np.abs(samples - median[:, :, None]) < (20 + .03 * median[:, :, None])).sum(axis=2)
    valid = (count >= 4) & (support >= .6 * count)
    median[~valid] = 0

    # Require two neighbors plus the center to reject isolated stereo matches.
    padded = np.pad(median, 1)
    votes = np.zeros_like(median)
    for y in range(3):
        for x in range(3):
            votes += np.abs(padded[y:y+h, x:x+w] - median) < 40 + .045 * median
    valid &= votes >= 3
    return np.where(valid, median / 1000, 0), valid * np.minimum(support / 5, 3)


def _propagate(depth, weight, photo):
    """Solve a weighted least-squares problem on neighboring image cells."""
    h, w = depth.shape
    color = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA).astype(float)
    cells = np.arange(h*w).reshape(h, w)
    # Each horizontal or vertical pair contributes a penalty for differing depths.
    # A sharp color edge weakens the penalty so the two sides can stay separate.
    u = np.r_[cells[:-1].ravel(), cells[:, :-1].ravel()]
    v = np.r_[cells[1:].ravel(), cells[:, 1:].ravel()]
    pixels = color.reshape(-1, 3)
    contrast = np.linalg.norm(pixels[u] - pixels[v], axis=1)
    strength = .001 + np.exp(-contrast / 23)
    neighbors = np.bincount(np.r_[u, v], weights=np.r_[strength, strength], minlength=h*w)
    # The small diagonal term keeps the system invertible and reduces confidence
    # far from an anchor. SciPy only stores the nonzero entries.
    diagonal = neighbors + weight.ravel() + .0002
    rows = np.r_[u, v, cells.ravel()]
    cols = np.r_[v, u, cells.ravel()]
    system = coo_matrix((np.r_[-strength, -strength, diagonal], (rows, cols))).tocsc()

    # Propagate evidence, depth and squared depth together. Their ratios give
    # the weighted mean and spread of the depths contributing to each estimate.
    z = depth.ravel()
    targets = weight.reshape(-1, 1) * np.column_stack((np.ones_like(z), z, z*z))
    evidence, first, second = spsolve(system, targets).T.reshape(3, h, w)
    divisor = np.maximum(evidence, 1e-8)
    mean = first / divisor
    spread = np.sqrt(np.maximum(0, second / divisor - mean**2))
    return evidence, mean, spread


# Maximum distance to a supported cell in pixels, and relative depth spread.
LIMITS = {"careful": (40, .04), "wide": (52, .065),
          "farther": (80, .065), "extended": (80, .09)}


def fill_depth(mm, photo, mode="careful", min_mm=450):
    """Return a copy. Only zero pixels near consistent observations can change."""
    if mode not in LIMITS:
        raise ValueError("Unknown depth completion mode")
    h, w = mm.shape
    if photo is None or photo.shape != (h, w, 3):
        raise ValueError("Expected a color image aligned with the depth frame")
    if h % 4 or w % 4 or h*w > 1280*800:
        raise ValueError("Depth completion needs multiples of 4 and at most 1,024,000 pixels")
    source = np.where((mm >= min_mm) & (mm <= 4000), mm, 0)
    depth, weight = _anchors(source)
    result = mm.copy()
    if not weight.any() or not (mm == 0).any():
        return result
    evidence, mean, spread = _propagate(depth, weight, photo)
    radius, tolerance = LIMITS[mode]
    distance = 4 * cv2.distanceTransform((weight == 0).astype(np.uint8), cv2.DIST_L2, 5)
    reliable = (evidence > .7) & (distance <= radius) & (spread < .03 + tolerance*mean)
    # Resizing two individually reliable cells can blend a foreground edge with
    # a distant wall. Check the combined spread again at the final pixel scale.
    estimate = cv2.resize(mean, (w, h))
    second = cv2.resize(spread**2 + mean**2, (w, h))
    fill = (mm == 0) & (cv2.resize(reliable.astype(np.float32), (w, h)) > .68)
    fill &= (second - estimate**2) < (.03 + tolerance*estimate)**2
    estimate *= 1000
    fill &= (estimate >= min_mm) & (estimate <= 4000)
    result[fill] = np.rint(estimate[fill]).astype(np.uint16)
    return result


def complete_scan(scan, photos, output, mode):
    """Stream a separate ATR1 copy, retaining sequence numbers and refined poses."""
    path = camera_path(scan)
    w, h = path["width"], path["height"]
    with scan.open("rb") as source, output.open("xb") as dest:
        dest.write(source.read(44))
        for i in range(len(path["poses"])):
            dest.write(source.read(104))
            mm = np.frombuffer(source.read(2*w*h), dtype="<u2").reshape(h, w)
            photo = cv2.imread(str(photos / f"color_{i}.png"))
            dest.write(fill_depth(mm, photo, mode).tobytes())
